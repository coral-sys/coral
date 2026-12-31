//! **What the state of the path says**, taken apart for its readers: records, tables, pages, rows
//! and lists.
use super::*;

verus! {

/// The run of which the groups speak is a run of the path, so `is_run_of_path` holds for at least
/// one run.
pub proof fn lemma_run_of<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
    ensures
        is_run_of_path(p, d, run_of(d, p.sides, p.lists.2)),
{
    let r = run_of(d, p.sides, p.lists.2);
    let bodies = arbitrary::<BodyValues>();
    reveal(path_state);
    assert(p.sides.inv()) by {
        reveal(sides_match_deployment);
    }
    assert(plans_run(d, p.lists.2)) by {
        reveal(lists_right);
    }
    p.sides.lemma_logs_are_logs(p.sides.logs());
    lemma_written_shape(d, p.lists.2, r.trace, bodies);
    lemma_records_are_of(p.lists.2, r);
    lemma_steps_written(d, r, p.lists.2, bodies);
    lemma_captures_of(&p.sides, r);
    reveal(is_run_of_path);
}

/// `path_holds`, clause by clause, in the form in which the session reads it.
pub proof fn lemma_path<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, r: Run)
    requires
        path_holds(p, d, r),
    ensures
        path_state(p, d) && is_run_of_path(p, d, r) && steps_written(d, r),
        p.sides.logs_are(r.logs) && r.sid == p.sides.sid() && r.given == given_of(&p.sides)
            && captures_are(&p.sides, r),
        records_are(p.lists.2, r) && (r.invocations.len() > 0 ==> r.invocations[0].plan
            == p.opened.1.load_plan) && loads_first(r, p.opened.1.load_plan),
        p.finished_records >= 1 ==> seen_upto(d, r, (p.finished_records - 1) as nat),
        made_given(p.opened.1.raw, r, p.homes.at_open()) && ranges_from_open(
            p.opened.1.raw,
            r,
            p.placed,
            p.homes.at_open(),
        ),
        records_placed(d, r, p.placed) && names_logged(r, p.placed, p.homes.log()) && marked_ranges(
            r,
            p.placed,
            p.homes.at_open(),
        ),
        pools_held(d, r, p.pools) && facts_given(d, r, p.sides.ran(), p.load),
{
    reveal(path_holds);
    reveal(is_run_of_path);
}

/// **Every byte that a host unit read as its source lies at or above the first name**: each source
/// is a part of a name.
pub proof fn lemma_sources_above<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
    ensures
        forall|x: (DeviceId, int), a: Addr|
            p.sides.ran().contains_key(x) && #[trigger] source_byte(p.sides.ran()[x], a) is Some
                ==> p.placed.start <= a.offset,
{
    reveal(path_state);
    reveal(record_ranges_right);
    reveal(names_right);
    reveal(names_above);
    reveal(units_named);
    p.homes.lemma_follows(p.names);
    let ran = p.sides.ran();
    assert forall|x: (DeviceId, int), a: Addr|
        ran.contains_key(x) && #[trigger] source_byte(ran[x], a) is Some implies p.placed.start
        <= a.offset by {
        assert(ran[x] is Unit);
        let (src, from, l) = (ran[x]->Unit_src, ran[x]->Unit_from, p.names.names());
        assert(gave(l, src, from));
        reveal(gave);
        reveal(names_ok);
        let n = choose|n: int| 0 <= n < l.len() && part_of(#[trigger] l[n], src, from);
        assert(p.names.start() <= l[n].0.base() <= src.base());
        assert(src.addrs().contains(a) && src.base() <= a.offset);
    }
}

/// **The clauses that speak of no run**, for the session, which reveals no group.
pub proof fn lemma_state<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
    ensures
        p.sides.uses_copy_stream() == p.opened.0.spec_uses_copy_stream(),
        p.sides.inv() && runs_on(p.sides, d) && handles_match_deployment(p.sides.devices()),
        forall|j: int|
            0 <= j < p.sides.hosts().len() ==> is_host(
                d.devices,
                (#[trigger] p.sides.hosts()[j]).host(),
            ),
        p.sides.arena().wf() && p.sides.arena().deployment() == d && group_joined(
            d,
            p.sides.devices(),
            p.comms,
        ),
        opened_ok::<B, K>(p.opened.0, p.opened.1, p.host.0) && p.opened.1.deployment == d,
        listed(p.host, p.sides, p.lists, d) && plans_run(d, p.lists.2),
        works_planned(d, p.sides, p.host, p.opened.0, (p.lists.0, p.lists.2)) && args_fit(
            d,
            p.lists.2,
        ),
        load_plan_only_loads(d, p.lists.2, p.opened.1.load_plan),
        p.finished_records <= p.next <= p.lists.0.len(),
        forall|q: int| 0 <= q < p.next ==> #[trigger] sent_whole(p.lists.0, q),
        slot_uses_knew_earlier(p.sides, (p.lists.0, p.lists.1)) && slots_at_ranges(
            p.opened.1.raw,
            p.lists.0,
            p.homes.at_open(),
        ),
        p.homes.fits(p.opened.1.raw) && memory_of(
            p.opened.1.raw,
            p.placed,
            p.homes.allocation_ranges_of_plans(),
        ) && p.placed.start == p.homes.first_name(),
        unwritten_placed(
            p.opened.1.raw,
            p.homes.allocation_ranges_of_plans(),
            p.homes.at_open(),
            Some(p.opened.1.load_plan as usize),
        ),
        sources_unwritten(p.opened.1.raw, p.homes.allocation_ranges_of_plans(), p.homes.at_open()),
        pools_fit(p.opened.1.raw, p.pools) && pools_sized(p.pools, p.stores) && pools_whole(
            p.opened.1.raw,
            p.pools,
        ),
        names_above(p.names, p.sides.arena().given()) && units_named(p.sides.ran(), p.names) && (
        p.next >= 1 ==> p.names.loaded()),
        items_named(p.lists.0, p.names),
        hosts_ran(p.sides, p.lists.0, p.lists.1),
        p.update@.len() == p.tables.len() && writers_right(
            p.opened.1.raw,
            p.opened.0.spec_plans(),
            p.writers,
        ),
        p.tables.len() == 0 ==> table_opened(
            p.opened.1.raw,
            Seq::empty(),
            p.opened.1.load_plan as usize,
            None,
        ),
        p.sides.live() ==> p.next == p.lists.0.len(),
        p.sides.live() && p.landed.len() == 0 ==> p.finished_records == first_waiting(
            p.in_flight,
            p.next,
        ),
        p.sides.live() ==> forall|i: int|
            0 <= i < p.landed.len() ==> #[trigger] outbox_of(p.sides, p.lists.0, p.landed[i]),
{
    reveal(path_state);
    reveal(sides_match_deployment);
    reveal(lists_right);
    reveal(record_ranges_right);
    reveal(names_right);
    reveal(tables_each);
    reveal(seen_right);
    reveal(slots_right);
    reveal(landed_right);
}

/// **What the state says about block table `i`**: only its update plans write it. Its notes are in
/// order, of its shape, and name pages of its store. Each run of them was submitted whole, with one
/// of its own plans.
pub proof fn lemma_state_table<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    i: int,
)
    requires
        path_state(p, d),
        0 <= i < p.tables.len(),
    ensures
        ({
            let (t, us, raw) = (p.tables[i], p.update@[i], p.opened.1.raw);
            let of = (raw, p.opened.1.load_plan, Some(t.shape));
            &&& p.update@.len() == p.tables.len() && plans_apart(p.update) && tables_apart(
                raw,
                p.update,
            )
            &&& table_matches_notes(
                of,
                p.opened.0.spec_plans(),
                (us, p.writers, t.page_count),
                (p.homes.allocation_ranges_of_plans(), p.homes.at_open()),
                t.notes,
                (p.lists.0, p.lists.2),
                p.next,
            )
            &&& tables_chain(t.notes) && tables_shaped(t.notes.0, Some(t.shape), t.page_count)
                && table_updates_sent_whole(t.notes, (p.lists.0, p.lists.2), p.next)
            &&& table_opened(raw, us, p.opened.1.load_plan as usize, Some(t.shape)) && update_given(
                us,
                t.notes,
                (p.lists.0, p.lists.2),
            )
            &&& update_plans_have_kind(p.opened.0.spec_plans(), us) && updates_keep(
                raw,
                us,
                Some(t.shape),
                t.page_count,
            )
            &&& table_range_unshared_by_plan(
                of,
                us,
                (p.homes.allocation_ranges_of_plans(), p.homes.at_open()),
            )
        }),
{
    reveal(path_state);
    reveal(tables_each);
    let made = (p.update, p.writers);
    let homes = (p.homes.allocation_ranges_of_plans(), p.homes.at_open());
    assert(one_table(
        (p.opened.1.raw, p.opened.1.load_plan),
        p.opened.0.spec_plans(),
        made,
        homes,
        p.tables,
        (p.lists.0, p.lists.2),
        (p.next, i),
    ));
    reveal(table_matches_notes);
}

/// **Each page number is looked up in the block table of its own store** (`pages_tabled`), which
/// startup checked and no call changes.
pub proof fn lemma_state_pages<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
    ensures
        pages_tabled(
            p.opened.1.raw,
            p.opened.0.spec_plans(),
            (p.pools, p.stores),
            p.update,
            p.shapes(),
        ),
{
    reveal(path_state);
}

/// **The pages that the plans load at places that the plan alone fixes are among those that the
/// stores set aside** (`reserved_pages_right`), which startup checked and no call changes.
pub proof fn lemma_state_reserved_pages_right<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
)
    requires
        path_state(p, d),
    ensures
        reserved_pages_right(d, p.opened.0.spec_plans(), p.pools, p.stores),
{
    reveal(path_state);
}

/// The block tables in the form with which the plans are compared (`rows_list`), one by one.
pub proof fn lemma_state_rows<B: Backend, K: HostKernel<B>>(p: PathView<B, K>)
    ensures
        rows_list(p.update, p.shapes()).len() == p.tables.len(),
        forall|t: int|
            0 <= t < p.tables.len() ==> #[trigger] rows_list(p.update, p.shapes())[t]
                == table_open::rows_of(p.update@[t], Some(p.tables[t].shape)),
{
    lemma_rows_list(p.update, p.shapes());
}

/// **What a record's frame and list are made from**: the homes follow the names, the names belong
/// to the sides' session, and the row map belongs to the sides. If plan `q` has slices, its
/// captured list is the plan's with its launches kept, and its slices replay any record that keeps
/// the captured addresses.
pub(in crate::session::path) proof fn lemma_state_lists<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    q: int,
)
    requires
        path_state(p, d),
        0 <= q < p.opened.1.raw.plans@.len(),
    ensures
        p.homes.follows(p.names) && p.names.sid() == p.sides.sid(),
        side_indices::indices_right(p.side_indices, p.sides),
        p.replays.len() == p.opened.1.raw.plans@.len() && plan_replays(
            p.opened.1.raw,
            q,
            p.sides.devices(),
            p.graphs,
            p.replays[q],
        ),
        p.replays[q].slices@.len() > 0 ==> {
            &&& list_grouped(
                p.opened.1.raw,
                q,
                p.opened.0.spec_plans()[q].spec_plan_host_reads(),
                p.opened.0.spec_plans()[q].spec_events().events@,
                p.replays[q].events.events@,
            )
            &&& launches_kept(
                p.opened.1.raw,
                q,
                p.replays[q].events.events@,
                p.replays[q].launches@,
            )
            &&& slices_launch(p.sides.devices(), p.replays[q].events.events@, p.replays[q].slices@)
            &&& places_once(p.replays[q].places@)
        },
{
    reveal(path_state);
    reveal(sides_match_deployment);
    reveal(names_right);
    reveal(graphs_right);
}

/// **A path may be closed**, after an error too: the state gives what the runner's teardown
/// requires. Each handle's live graphs are on the path's list, each once, and each token belongs to
/// its handle.
pub(crate) proof fn lemma_may_close<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
    ensures
        p.sides.inv(),
        graphs_owned(p.graphs, p.sides.devices()),
        tokens_right::<B>(p.comms, p.sides.devices()),
{
    reveal(path_state);
    reveal(sides_match_deployment);
    reveal(group_joined);
    reveal(graphs_right);
}

/// While the path is live, the slots and the latest evidence are what the next `submit_record`
/// requires (`lemma_may_submit`).
pub proof fn lemma_next_may_go<B: Backend>(
    of: SlotCountInputs,
    sides: Sides<B>,
    lists: PathLists,
    free: Seq<TransferSlots<B>>,
    used: (Seq<InFlightSubmission<B>>, Seq<DevRange>, Seq<((nat, int), FinishedReadback<B>)>),
    at: (nat, nat),
    made: Seq<AllocationRange>,
)
    requires
        slots_right(of, sides, lists, free, used, at, made),
        sides.live(),
    ensures
        ready_for_record(sides, None, at.1) && slots_ready_for_record(sides, free, at.1),
        evidence_listed(sides, free, lists.0, lists.1),
        slots_last(sides, (lists.0, lists.1), free) && slots_apart(free),
{
    reveal(slots_right);
}

/// With `runs_agree_on_path`, the records of each run extend those of the other.
pub proof fn lemma_same_records(a: Run, b: Run)
    requires
        runs_agree_on_path(a, b),
    ensures
        records_extend(a.invocations, b.invocations) && a.invocations.len() == b.invocations.len()
            && a.logs == b.logs,
{
    reveal(runs_agree_on_path);
    reveal(same_steps);
    reveal(records_extend);
}

/// **Two runs of one path have the same records, of the same shape**, so a clause about `run_of`
/// holds for every run.
pub proof fn lemma_two_runs<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r0: Run,
    r1: Run,
)
    requires
        p.sides.inv(),
        is_run_of_path(p, d, r0),
        is_run_of_path(p, d, r1),
    ensures
        runs_agree_on_path(r0, r1),
        same_shape(r0, r1),
{
    reveal(is_run_of_path);
    p.sides.lemma_logs_are_logs(r0.logs);
    p.sides.lemma_logs_are_logs(r1.logs);
    lemma_records_are(p.lists.2, r0);
    lemma_records_are(p.lists.2, r1);
    let l = p.lists.2;
    assert(same_steps(r0, r1)) by {
        reveal(same_steps);
        assert forall|k: int|
            #![trigger r1.invocations[k]]
            #![trigger r0.invocations[k]]
            0 <= k < r0.invocations.len() implies r1.invocations[k].plan == r0.invocations[k].plan
            && r1.invocations[k].args == r0.invocations[k].args && r1.invocations[k].steps
            == r0.invocations[k].steps && r1.invocations[k].names == r0.invocations[k].names by {
            let x = l[k];
            assert(x.plan == r0.invocations[k].plan && x.plan == r1.invocations[k].plan);
        }
    }
    assert(runs_agree_on_path(r0, r1)) by {
        reveal(runs_agree_on_path);
    }
    lemma_steps_shape(d, r0);
    lemma_steps_shape(d, r1);
    assert(same_shape(r0, r1)) by {
        reveal(same_shape);
        reveal(same_steps);
        assert forall|k: int|
            #![trigger r1.invocations[k]]
            0 <= k < r0.invocations.len() implies r1.invocations[k].units.len()
            == r0.invocations[k].units.len() && forall|u: int|
            #![trigger r1.invocations[k].units[u]]
            0 <= u < r0.invocations[k].units.len() ==> r1.invocations[k].units[u].events.len()
                == r0.invocations[k].units[u].events.len() by {
            assert(invocation_shape_ok(d, r0.invocations[k]) && invocation_shape_ok(
                d,
                r1.invocations[k],
            ));
        }
    }
}

} // verus!
