//! **The groups hold for a path that was just opened**, with one lemma for each group. Nothing was
//! submitted, so each group only says what verified startup checked or made. The slots' lemma is in
//! `slots_at_open`, the homes' is `groups::lemma_homes_open`, and the graphs' group is in the
//! capture's own contract.
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::memory::{handle_gave_memory, handles_gave_memory},
    crate::session::homes::opened::SessionAllocations,
    crate::session::homes::AllocationRange,
    crate::session::host_writes::SessionPlaces,
    crate::session::kept_args::memory_of,
    crate::session::made_homes::ranges_given_by_handles,
    crate::session::control::planned::works_planned,
    crate::session::homes::kept::Ragged,
    crate::session::opened_ok::{OpenCtx, lemma_opened_plan, opened_ok, plan_ok},
    crate::session::opened_plans::{OpenedPlans, PlanOpened},
    super::tables::{lemma_one_opened, tables_opened},
    crate::session::path::each_table::{
        lemma_tables_new, one_table, tables_each, initial_table_notes,
    },
    crate::session::path::groups::*,
    crate::session::path::joins::{group_joined, joins_of},
    crate::session::pinned_ingress::{LoadedWeights, lemma_facts_none},
    coral_runtime_table_checks::staged_facts::record_writer::PlanBlockWriter,
    coral_runtime_table_checks::staged_facts::carried::table_facts::updates_keep,
    coral_runtime_table_checks::staged_facts::table_open::{UpdatePlan, table_opened},
    coral_runtime_runner::runner::event_work::SideIndices,
    coral_runtime_runner::runner::record::between::{
        handles_match_deployment, lemma_devices_are, lemma_listed_none, lemma_open_captured,
        lemma_runs_on, lemma_runs_on_new, runs_on, slots_ready_for_record,
    },
    coral_runtime_runner::runner::record::kept::{LoggedHostRead, InvocationSubmission},
    coral_runtime_runner::runner::record::listed::listed,
    coral_runtime_runner::runner::side_indices,
    coral_runtime_runner::runner::runs::only_captured,
    coral_runtime_runner::runner::sides::replay::RunGraph,
    coral_runtime_runner::runner::sides::teardown::{graphs_listed, graphs_owned},
    coral_runtime_runner::runner::sides::{Sides, run_log},
    coral_collections::nested_lists::NestedLists,
    coral_plan_ir::data::DeploymentData,
    coral_runtime_plugin::plugin::backend::{Backend, HostKernel, same_handle},
    coral_runtime_plugin::plugin::host_sources::{HostAddresses, ranges_below},
    coral_runtime_plugin::plugin::open::{
        SealedCommunicatorsView, OpenedParts, devices_opened, each_new, host_set, hosts_new,
        opened_new, token_right, tokens_right,
    },
    coral_spec::execution::plan_verifier::{Deployment, is_host},
    coral_spec::execution::kernel_contract::CommId,
    coral_spec::execution::memory::DeviceId,
    coral_spec::execution::run::written::{BodyValues, SubmittedInvocation, plans_run},
    coral_spec::execution::run::RecordedGraph,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::written::lemma_written_shape;

verus! {

/// **Sides to which nothing was submitted**, over the deployment's opened devices.
#[verifier::opaque]
pub(super) open spec fn sides_new<B: Backend>(
    d: Deployment,
    s: Sides<B>,
    comms: SealedCommunicatorsView<B>,
) -> bool {
    &&& s.inv() && s.live() && runs_on(s, d) && handles_match_deployment(s.devices())
        && group_joined(d, s.devices(), comms)
    &&& s.arena().wf() && s.arena().deployment() == d && captures_live(s.devices())
    &&& forall|e: int|
        0 <= e < s.devices().len() ==> run_log((#[trigger] s.devices()[e]).view()).len() == 0
    &&& forall|j: int|
        0 <= j < s.hosts().len() ==> is_host(d.devices, (#[trigger] s.hosts()[j]).host())
            && s.hosts()[j].log().len() == 0 && s.hosts()[j].ran().len() == 0
}

/// `sides_new` for the sides made of the opened devices, after the arena allocated their memory.
pub(super) proof fn lemma_sides_new<B: Backend>(d: Deployment, p: OpenedParts<B>, s: Sides<B>)
    requires
        p.right(d),
        handles_gave_memory(p.devs@, s.devices()),
        s.hosts() == p.hosts@,
        s.inv() && s.live() && s.devices().len() > 0,
        handles_match_deployment(s.devices()),
        s.arena().wf() && s.arena().deployment() == d,
        forall|e: int|
            0 <= e < s.devices().len() ==> (#[trigger] s.devices()[e]).view().deployment == d
                && run_log(s.devices()[e].view()).len() == 0,
    ensures
        sides_new(d, s, p.comms@),
{
    let (devs, js, device_ids) = (s.devices(), p.joins@, p.device_ids@);
    reveal(OpenedParts::right);
    reveal(devices_opened);
    lemma_opened_views(d, p, devs);
    lemma_runs_on_new(s, d);
    assert(group_joined(d, devs, p.comms@)) by {
        reveal(group_joined);
        assert(gpu_ids_of(devs) =~= device_ids);
        assert(joins_of(devs) =~= js);
        reveal(tokens_right);
        reveal(token_right);
        assert forall|i: int| 0 <= i < devs.len() implies token_right::<B>(
            #[trigger] p.comms@[i],
            devs[i].view(),
        ) by {
            assert(token_right::<B>(p.comms@[i], p.devs@[i].view()));
        }
    }
    assert(captures_live(devs)) by {
        reveal(captures_live);
    }
    reveal(hosts_new);
    reveal(sides_new);
}

/// Each handle has its device, its host and its communicator from verified startup, and is
/// the one that its token names.
pub(super) proof fn lemma_opened_views<B: Backend>(d: Deployment, p: OpenedParts<B>, devs: Seq<B>)
    requires
        each_new(p.devs@, d, p.device_ids@, p.homes@, p.session.sid(), p.joins@),
        handles_gave_memory(p.devs@, devs),
    ensures
        devs.len() == p.device_ids@.len() && devs.len() == p.joins@.len() && devs.len()
            == p.devs@.len() && devs.len() == p.homes@.len(),
        forall|i: int|
            0 <= i < devs.len() ==> {
                let (v, w) = (p.devs@[i].view(), (#[trigger] devs[i]).view());
                &&& w.device == DeviceId(p.device_ids@[i] as nat) && w.host == DeviceId(
                    p.homes@[i] as nat,
                ) && w.hosts == host_set(d)
                &&& w.joins == p.joins@[i] && w.sid == v.sid && w.device == v.device && w.number
                    == v.number && w.joins == v.joins
                &&& w.graph_comms == IMap::<nat, ISet<CommId>>::empty() && w.captured == IMap::<
                    nat,
                    RecordedGraph,
                >::empty()
            },
{
    reveal(each_new);
    reveal(handles_gave_memory);
    assert forall|i: int| 0 <= i < devs.len() implies {
        let (v, w) = (p.devs@[i].view(), (#[trigger] devs[i]).view());
        &&& w.device == DeviceId(p.device_ids@[i] as nat) && w.host == DeviceId(p.homes@[i] as nat)
            && w.hosts == host_set(d)
        &&& w.joins == p.joins@[i] && w.sid == v.sid && w.device == v.device && w.number == v.number
            && w.joins == v.joins
        &&& w.graph_comms == IMap::<nat, ISet<CommId>>::empty() && w.captured == IMap::<
            nat,
            RecordedGraph,
        >::empty()
    } by {
        assert(handle_gave_memory(p.devs@[i].view(), devs[i].view()));
        assert(opened_new(
            p.devs@[i].view(),
            d,
            p.device_ids@[i],
            p.homes@[i],
            p.session.sid(),
            p.joins@[i],
        ));
        reveal(opened_new);
    }
}

/// No handle's device is a host.
pub(super) proof fn lemma_no_host<B: Backend>(devs: Seq<B>)
    requires
        handles_match_deployment(devs),
    ensures
        forall|e: int|
            0 <= e < devs.len() ==> !is_host(
                (#[trigger] devs[e]).view().deployment.devices,
                devs[e].view().device,
            ),
{
    lemma_devices_are(devs);
}

/// No handle has a graph after startup, so an empty list for each names them all. The teardown
/// requires this if the graphs are never made.
pub(super) proof fn lemma_no_graphs<B: Backend>(gs: NestedLists<RunGraph<B>>, devs: Seq<B>)
    requires
        gs@ == Seq::new(devs.len(), |i: int| Seq::<RunGraph<B>>::empty()),
        forall|i: int|
            0 <= i < devs.len() ==> (#[trigger] devs[i]).view().graph_comms == IMap::<
                nat,
                ISet<CommId>,
            >::empty(),
    ensures
        graphs_owned(gs, devs),
{
    reveal(graphs_owned);
    reveal(graphs_listed);
}

/// `sides_new` still holds after graphs were captured.
pub(super) proof fn lemma_sides_captured<B: Backend>(
    d: Deployment,
    s0: Sides<B>,
    s1: Sides<B>,
    comms: SealedCommunicatorsView<B>,
)
    requires
        sides_new(d, s0, comms),
        s1.inv() && s1.live() && s1.arena() == s0.arena() && s1.hosts() == s0.hosts()
            && s1.devices().len() == s0.devices().len(),
        forall|e: int|
            #![trigger s0.devices()[e]]
            #![trigger s1.devices()[e]]
            0 <= e < s0.devices().len() ==> only_captured(
                s0.devices()[e].view(),
                s1.devices()[e].view(),
            ),
    ensures
        sides_new(d, s1, comms),
{
    reveal(sides_new);
    lemma_captured_views(s0, s1);
    lemma_runs_on(s0, d);
    lemma_runs_on_new(s1, d);
    assert(handles_match_deployment(s1.devices())) by {
        lemma_open_captured(s0, s1);
    }
    assert(group_joined(d, s1.devices(), comms)) by {
        reveal(group_joined);
        reveal(tokens_right);
        reveal(token_right);
        assert(gpu_ids_of(s1.devices()) =~= gpu_ids_of(s0.devices()));
        assert(joins_of(s1.devices()) =~= joins_of(s0.devices()));
    }
    lemma_captures_live(s0.devices(), s1.devices());
}

/// What a capture leaves unchanged in each handle, field by field.
pub(super) proof fn lemma_captured_views<B: Backend>(s0: Sides<B>, s1: Sides<B>)
    requires
        s1.devices().len() == s0.devices().len(),
        forall|e: int|
            #![trigger s0.devices()[e]]
            #![trigger s1.devices()[e]]
            0 <= e < s0.devices().len() ==> only_captured(
                s0.devices()[e].view(),
                s1.devices()[e].view(),
            ),
    ensures
        forall|e: int|
            #![trigger s0.devices()[e]]
            #![trigger s1.devices()[e]]
            0 <= e < s0.devices().len() ==> {
                let (v, w) = (s0.devices()[e].view(), s1.devices()[e].view());
                &&& w.device == v.device && w.host == v.host && w.hosts == v.hosts && w.sid == v.sid
                    && w.deployment == v.deployment
                &&& w.number == v.number && w.given == v.given && w.joins == v.joins && run_log(w)
                    == run_log(v)
            },
{
    reveal(only_captured);
    reveal(same_handle);
}

/// For new sides, each token belongs to its handle.
pub(super) proof fn lemma_new_tokens<B: Backend>(
    d: Deployment,
    s: Sides<B>,
    comms: SealedCommunicatorsView<B>,
)
    requires
        sides_new(d, s, comms),
    ensures
        tokens_right::<B>(comms, s.devices()),
{
    reveal(sides_new);
    reveal(group_joined);
}

/// This stays true after graphs were captured, also if a capture failed.
pub(super) proof fn lemma_tokens_captured<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    comms: SealedCommunicatorsView<B>,
)
    requires
        tokens_right::<B>(comms, s0.devices()) && s1.devices().len() == s0.devices().len(),
        forall|e: int|
            #![trigger s0.devices()[e]]
            #![trigger s1.devices()[e]]
            0 <= e < s0.devices().len() ==> only_captured(
                s0.devices()[e].view(),
                s1.devices()[e].view(),
            ),
    ensures
        tokens_right::<B>(comms, s1.devices()),
{
    lemma_captured_views(s0, s1);
    reveal(tokens_right);
    reveal(token_right);
    assert forall|i: int| 0 <= i < s1.devices().len() implies token_right::<B>(
        #[trigger] comms[i],
        s1.devices()[i].view(),
    ) by {
        assert(token_right::<B>(comms[i], s0.devices()[i].view()));
    }
}

/// The group of the rows.
pub(super) proof fn lemma_rows_open<B: Backend>(
    d: Deployment,
    raw: DeploymentData,
    s: Sides<B>,
    comms: SealedCommunicatorsView<B>,
    side_indices: SideIndices,
    made: Seq<AllocationRange>,
)
    requires
        sides_new(d, s, comms),
        side_indices::indices_right(side_indices, s),
        ranges_given_by_handles(raw, s.devices(), made),
    ensures
        sides_match_deployment(d, raw, s, comms, side_indices, made),
{
    reveal(sides_new);
    reveal(sides_match_deployment);
}

/// The group of the lists. `opened`: the plans with their units in the session's list.
pub(super) proof fn lemma_lists_open<B: Backend, K: HostKernel<B>>(
    d: Deployment,
    host: (K, Seq<K::Unit>),
    opened: (OpenedPlans<K::Unit>, OpenCtx),
    s: Sides<B>,
    comms: SealedCommunicatorsView<B>,
)
    requires
        opened_ok::<B, K>(opened.0, opened.1, host.0) && opened.1.deployment == d,
        reads_apart(opened.0, s.devices()),
        sides_new(d, s, comms),
    ensures
        lists_right(d, host, opened, s, (Seq::empty(), Seq::empty(), Seq::empty()), 0),
{
    reveal(lists_right);
    assert(listed(
        host,
        s,
        (
            Seq::<InvocationSubmission<'static>>::empty(),
            Seq::<LoggedHostRead>::empty(),
            Seq::<SubmittedInvocation>::empty(),
        ),
        d,
    )) by {
        reveal(sides_new);
        lemma_listed_none::<B, K>(host, s, d);
    }
    reveal(plans_run);
    reveal(works_planned);
    reveal(args_fit);
    reveal(load_plan_only_loads);
    reveal(host_reads_right);
    assert forall|p: int, x: int|
        0 <= p < opened.0.spec_plans().len() && 0 <= x
            < opened.0.spec_plans()[p].spec_read_hosts().len() implies #[trigger] opened.0.spec_plans()[p].spec_read_hosts()[x]
        < opened.0.spec_hosts().len() by {
        reveal(sides_new);
        lemma_runs_on(s, d);
        let first = s.devices()[0];
        reveal(reads_apart);
    }
    reveal(reads_apart);
    assert forall|p: int| 0 <= p < opened.0.spec_plans().len() implies (
    #[trigger] opened.0.spec_plans()[p]).spec_read_hosts().len()
        == opened.0.spec_plans()[p].spec_plan_host_reads().len() by {
        lemma_opened_len::<B, K>(opened.0, opened.1, host.0);
        lemma_opened_plan::<B, K>(opened.0, opened.1, host.0, p);
        reveal(plan_ok);
    }
}

/// There is one opened plan for each plan.
pub(super) proof fn lemma_opened_len<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
)
    requires
        opened_ok::<B, K>(o, c, k),
    ensures
        o.spec_plans().len() == c.raw.plans@.len(),
{
    reveal(opened_ok);
}

/// Each host read of a plan is on a host that is no GPU's home host
/// (`host_reads_right` without records).
#[verifier::opaque]
pub(super) open spec fn reads_apart<B: Backend, U>(o: OpenedPlans<U>, devs: Seq<B>) -> bool {
    forall|p: int, x: int, e: int|
        #![trigger o.spec_plans()[p].spec_read_hosts()[x], devs[e]]
        0 <= p < o.spec_plans().len() && 0 <= x < o.spec_plans()[p].spec_read_hosts().len() && 0
            <= e < devs.len() ==> o.spec_plans()[p].spec_read_hosts()[x] < o.spec_hosts().len()
            && DeviceId(o.spec_hosts()[o.spec_plans()[p].spec_read_hosts()[x] as int] as nat)
            != devs[e].view().host
}

/// The places that a new path records: its plans' frames and homes, and none of a record.
pub(super) open spec fn places_new(
    raw: DeploymentData,
    homes: SessionAllocations,
) -> SessionPlaces {
    SessionPlaces {
        frames: raw.plans@.map_values(|p: coral_plan_ir::data::PlanData| p.frame),
        invocation_homes: |k: int| Seq::<AllocationRange>::empty(),
        allocation_homes: |q: int| homes.allocation_ranges_of_plans()@[q],
        host_homes: homes.at_open(),
        start: homes.first_name(),
    }
}

/// `reads_apart` still holds, since a handle keeps its home host.
pub(super) proof fn lemma_reads_apart_stay<B: Backend, U>(o: OpenedPlans<U>, a: Seq<B>, b: Seq<B>)
    requires
        reads_apart(o, a) && a.len() == b.len(),
        forall|e: int| 0 <= e < a.len() ==> (#[trigger] b[e]).view().host == a[e].view().host,
    ensures
        reads_apart(o, b),
{
    reveal(reads_apart);
    assert forall|p: int, x: int, e: int|
        #![trigger o.spec_plans()[p].spec_read_hosts()[x], b[e]]
        0 <= p < o.spec_plans().len() && 0 <= x < o.spec_plans()[p].spec_read_hosts().len() && 0
            <= e < b.len() implies o.spec_plans()[p].spec_read_hosts()[x] < o.spec_hosts().len()
        && DeviceId(o.spec_hosts()[o.spec_plans()[p].spec_read_hosts()[x] as int] as nat)
        != b[e].view().host by {
        assert(b[e].view().host == a[e].view().host);
        assert(DeviceId(o.spec_hosts()[o.spec_plans()[p].spec_read_hosts()[x] as int] as nat)
            != a[e].view().host);
    }
}

/// A handle keeps its device and its home host while it allocates memory and captures
/// graphs.
pub(super) proof fn lemma_hosts_stay<B: Backend>(devs: Seq<B>, s0: Sides<B>, s1: Sides<B>)
    requires
        handles_gave_memory(devs, s0.devices()) && s1.devices().len() == s0.devices().len(),
        forall|e: int|
            #![trigger s0.devices()[e]]
            #![trigger s1.devices()[e]]
            0 <= e < s0.devices().len() ==> only_captured(
                s0.devices()[e].view(),
                s1.devices()[e].view(),
            ),
    ensures
        s1.devices().len() == devs.len() && forall|e: int|
            0 <= e < devs.len() ==> (#[trigger] s1.devices()[e]).view().host == devs[e].view().host
                && s1.devices()[e].view().device == devs[e].view().device,
{
    lemma_captured_views(s0, s1);
    reveal(handles_gave_memory);
    assert forall|e: int| 0 <= e < devs.len() implies (#[trigger] s1.devices()[e]).view().host
        == devs[e].view().host && s1.devices()[e].view().device == devs[e].view().device by {
        assert(handle_gave_memory(devs[e].view(), s0.devices()[e].view()));
    }
}

/// What the group of the homes requires of `places_new` (`groups::lemma_homes_open`).
pub(super) proof fn lemma_places_new(raw: DeploymentData, homes: SessionAllocations)
    ensures
        memory_of(raw, places_new(raw, homes), homes.allocation_ranges_of_plans()) && places_new(
            raw,
            homes,
        ).start == homes.first_name(),
{
    reveal(memory_of);
}

/// The group of the names.
pub(super) proof fn lemma_names_open<B: Backend>(
    d: Deployment,
    names: HostAddresses,
    s: Sides<B>,
    comms: SealedCommunicatorsView<B>,
    load: LoadedWeights,
    homes: SessionAllocations,
)
    requires
        sides_new(d, s, comms),
        names.wf() && names.sid() == s.sid() && homes.follows(names) && names.names().len() == 0,
        ranges_below(s.arena().given(), names.start() - 1),
    ensures
        names_right(d, names, s, (Seq::empty(), Seq::empty(), Seq::empty()), 0, load, homes),
{
    reveal(sides_new);
    reveal(names_right);
    reveal(names_above);
    reveal(units_named);
    reveal(items_named);
    reveal(hosts_ran);
    names.lemma_names();
    assert forall|x: (DeviceId, int)| #[trigger] s.ran().contains_key(x) implies false by {
        let _j = s.lemma_ran_only(x);
    }
    let r = run_of(d, s, Seq::empty());
    assert(r.invocations.len() == 0) by {
        reveal(plans_run);
        lemma_written_shape(d, Seq::empty(), r.trace, arbitrary::<BodyValues>());
    }
    lemma_facts_none(d, r, s.ran(), load);
}

/// One block table.
proof fn lemma_tables_open<U>(
    of: (DeploymentData, int, Option<(int, int)>),
    plans: Seq<PlanOpened<U>>,
    made: (Seq<UpdatePlan>, Seq<Option<PlanBlockWriter>>, int),
    homes: (Ragged<usize>, Seq<AllocationRange>),
)
    requires
        table_opened(of.0, made.0, of.1 as usize, of.2) && update_plans_have_kind(plans, made.0)
            && writers_right(of.0, plans, made.1),
        updates_keep(of.0, made.0, of.2, made.2),
        table_range_unshared_by_plan(of, made.0, homes),
    ensures
        table_matches_notes(
            of,
            plans,
            made,
            homes,
            (Seq::empty(), Seq::empty(), Seq::empty()),
            (Seq::empty(), Seq::empty()),
            0,
        ),
{
    reveal(table_matches_notes);
    reveal(tables_chain);
    reveal(tables_shaped);
    reveal(table_updates_sent_whole);
    reveal(update_given);
}

/// The group of every block table. `made`: the update plans of each table, and every plan's writer.
/// `size`: the shape of each table and the number of pages in its store.
pub(super) proof fn lemma_each_open<U>(
    of: (DeploymentData, int),
    plans: Seq<PlanOpened<U>>,
    made: (Ragged<UpdatePlan>, Seq<Option<PlanBlockWriter>>),
    homes: (Ragged<usize>, Seq<AllocationRange>),
    size: super::TableShapesAndPages,
)
    requires
        tables_opened(of.0, of.1, plans, made.0, size.0, size.1) && writers_right(
            of.0,
            plans,
            made.1,
        ),
        table_ranges_unshared(of, made.0, size.0, homes),
    ensures
        tables_each(
            of,
            plans,
            made,
            homes,
            initial_table_notes(size.0, size.1),
            (Seq::empty(), Seq::empty()),
            0,
        ),
{
    let ts = initial_table_notes(size.0, size.1);
    lemma_tables_new(size.0, size.1);
    assert forall|i: int| 0 <= i < ts.len() implies #[trigger] one_table(
        of,
        plans,
        made,
        homes,
        ts,
        (Seq::empty(), Seq::empty()),
        (0, i),
    ) by {
        let own = (of.0, of.1, Some(size.0[i]));
        lemma_one_opened(of.0, of.1, plans, made.0, size.0, size.1, i);
        assert(table_range_unshared_by_plan(own, made.0@[i], homes)) by {
            reveal(table_ranges_unshared);
        }
        lemma_tables_open(own, plans, (made.0@[i], made.1, size.1[i]), homes);
    }
    reveal(tables_opened);
    reveal(tables_each);
}

/// `table_range_unshared_by_plan` for every block table: no other plan writes to its home.
#[verifier::opaque]
pub(super) open spec fn table_ranges_unshared(
    of: (DeploymentData, int),
    update: Ragged<UpdatePlan>,
    shapes: Seq<(int, int)>,
    homes: (Ragged<usize>, Seq<AllocationRange>),
) -> bool {
    forall|t: int|
        0 <= t < shapes.len() ==> table_range_unshared_by_plan(
            (of.0, of.1, Some(#[trigger] shapes[t])),
            update@[t],
            homes,
        )
}

/// The group of what was seen.
pub(super) proof fn lemma_seen_open<B: Backend>(d: Deployment, s: Sides<B>)
    ensures
        seen_right(d, s, (Seq::empty(), Seq::empty(), Seq::empty()), (0, 0), (0, 0)),
{
    reveal(seen_right);
}

} // verus!
