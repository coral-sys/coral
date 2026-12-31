//! The plans are sealed (`seal_physical`), every contract is declared, and the host's buffer has
//! one use in each plan: plans 1 and 5 fill it, plan 3 sends it.
#[cfg(verus_keep_ghost)]
use super::deploy::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// **Every unit runs a declared contract.** So the claim's assumptions are asked of this
/// deployment.
pub proof fn lemma_declared()
    ensures
        contracts_declared(offload(), declared()),
{
    let d = offload();
    lemma_plan(0);
    reveal(contracts_declared);
    assert forall|p: int, u: int|
        0 <= p < d.plans.len() && 0 <= u < d.plans[p].units.len() implies declared().contains(
        (p as nat, #[trigger] d.plans[p].units[u].contract),
    ) by {
        lemma_plan(p);
    }
}

/// No event of a plan stands before another.
proof fn lemma_no_plan_order(q: nat, u: int, j: int, u2: int, j2: int)
    requires
        q < 6 && plan_event(offload(), q, u, j) && plan_event(offload(), q, u2, j2),
    ensures
        !plan_unordered(offload(), q, u, j, u2, j2),
{
    lemma_plan(q as int);
    lemma_plan_event(q, u, j);
    lemma_plan_event(q, u2, j2);
}

/// No event asks an integer fact.
proof fn lemma_sources()
    ensures
        int_facts_sourced(offload()),
{
    let d = offload();
    lemma_plan(0);
    assert forall|q: nat, a: Args, u: int, j: int, f: int|
        q < d.plans.len() && args_ok(d, q, a) && plan_event(d, q, u, j) && 0 <= f < contract_of(
            d,
            q,
            u,
        ).events[j].int_pre.len() implies #[trigger] int_fact_sourced(d, q, a, u, j, f) by {
        lemma_plan_event(q, u, j);
        lemma_plan(q as int);
    }
    assert forall|q: nat| q < d.plans.len() implies (#[trigger] d.plans[q as int]).exit.len()
        == 0 by {
        lemma_plan(q as int);
    }
}

proof fn lemma_facts_reach()
    ensures
        reaching_defs_int_ok(offload()),
{
    let d = offload();
    lemma_plan(0);
    assert forall|st: PlanInvocation| #[trigger]
        invocation_shape_ok(d, st) && invocation_args_ok(d, st) && int_entry_holds(
            d,
            st,
        ) implies events_int_pre(d, st) && int_exit_holds(d, st) by {
        lemma_plan(st.plan as int);
        assert forall|u: int, j: int|
            0 <= u < st.units.len() && 0 <= j < st.units[u].events.len() implies ints_hold(
            contract_of(d, st.plan, u).events[j].int_pre,
            (#[trigger] st.units[u].events[j]).m0,
            st.args,
        ) by {
            assert(u == 0 && st.units[u].events.len() == contract_of(d, st.plan, u).events.len());
            assert(j == 0 && event_at(st.plan as int).int_pre.len() == 0);
        }
    }
}

/// No plan takes or gives a value of the graph.
proof fn lemma_no_value(st: PlanInvocation, cx: CodecEnv, env: Env)
    requires
        st.plan < 6 && st.units.len() == 1,
    ensures
        producers_first(offload(), st) && unit_inputs_stored(cx, offload(), st, env, 0)
            && exit_holds(cx, offload(), st, env),
{
    let d = offload();
    lemma_plan(st.plan as int);
    assert forall|u: int| 0 <= u < 1 implies (#[trigger] contract_of(d, st.plan, u)).inputs.len()
        == 0 by {
        assert(u == 0);
    }
}

proof fn lemma_no_value_run(w: EvaluationContext, st: PlanInvocation, env: Env)
    requires
        reach_premises(offload(), w, st, env),
    ensures
        producers_first(offload(), st),
        forall|u: int|
            0 <= u < st.units.len() && #[trigger] outputs_before(w.codecs, offload(), st, env, u)
                ==> unit_inputs_stored(w.codecs, offload(), st, env, u),
        exit_holds(w.codecs, offload(), st, env),
{
    hide(offload);
    lemma_plan(0);
    lemma_plan(st.plan as int);
    lemma_no_value(st, w.codecs, env);
}

proof fn lemma_no_values()
    ensures
        reaching_values_ok(offload()),
{
    hide(offload);
    let d = offload();
    assert forall|w: EvaluationContext, st: PlanInvocation, env: Env| #[trigger]
        reach_premises(d, w, st, env) implies producers_first(d, st) && (forall|u: int|
        0 <= u < st.units.len() && #[trigger] outputs_before(w.codecs, d, st, env, u)
            ==> unit_inputs_stored(w.codecs, d, st, env, u)) && exit_holds(
        w.codecs,
        d,
        st,
        env,
    ) by {
        lemma_no_value_run(w, st, env);
    }
}

proof fn lemma_devices()
    ensures
        devices_ok(offload()),
{
    let d = offload();
    let ds = d.devices;
    lemma_plan(0);
    assert(ds.len() == 2 && ds[0].kind is Host && !(ds[1].kind is Host) && ds[0].node == 0
        && ds[1].node == 0);
    assert forall|i: int, j: int| 0 <= i < j < ds.len() implies #[trigger] ds[i]
        != #[trigger] ds[j] by {
        assert(i == 0 && j == 1);
    }
    assert forall|i: int| 0 <= i < ds.len() implies ds[0].node == (#[trigger] ds[i]).node by {
        assert(i == 0 || i == 1);
    }
    assert forall|q: int, u: int, j: int, l: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
            d,
            q as nat,
            u,
        ).events.len() && 0 <= l < contract_of(d, q as nat, u).events[j].launches.len() implies ({
        let launch = #[trigger] contract_of(d, q as nat, u).events[j].launches[l];
        launch.device.0 < ds.len() && (launch.peer matches Some(p) ==> p.0 < ds.len())
    }) by {
        lemma_plan(q);
        lemma_plan_event(q as nat, u, j);
        assert(l == 0);
    }
    assert forall|q: int, a: AllocId|
        0 <= q < d.plans.len() && #[trigger] d.plans[q].frame.allocs.contains_key(
            a,
        ) implies d.plans[q].frame.allocs[a].device.0 < ds.len() by {
        lemma_plan(q);
    }
    reveal(devices_ok);
}

/// What the event of plan `q` touches it may touch: the card's bytes by its launch, the slot by the
/// peer.
proof fn lemma_touches(q: int, b: BufferId)
    requires
        0 <= q < 6,
    ensures
        event_touches(event_at(q), b) ==> frame().buffers.contains_key(b) && may_touch(
            event_at(q),
            buffer_device(frame(), b),
        ) && reaches(launch_of(q), buffer_device(frame(), b)),
        event_touches(event_at(q), b) ==> slot_names(event_at(q), frame(), b) && event_accesses(
            event_at(q),
            b,
        ),
{
    let (e, f) = (event_at(q), frame());
    lemma_plan(q);
    lemma_names(q, b);
    if event_touches(e, b) {
        let l = e.launches[0];
        assert(launched_on(e, card()));
        assert(f.buffers[b].alloc == AllocId(b.0) && buffer_device(f, b) == place(
            b.0 as int,
        ).device);
        assert(reaches(l, buffer_device(f, b)));
        let s: int = if b.0 == from_of(q) {
            0
        } else {
            1
        };
        assert(l.slots[s] == ptr_to(b.0 as int));
        assert(slot_names(e, f, b)) by {
            reveal(slot_names);
        }
        assert(event_accesses(e, b)) by {
            reveal(event_accesses);
            if b.0 == from_of(q) {
                assert(e.reads[0] == byte_view(from_of(q)) && e.reads[0].cells[0].buffer == b);
            } else {
                assert(e.writes[0] == byte_view(to_of(q)) && e.writes[0].write_units[0].buffer
                    == b);
            }
        }
    }
}

proof fn lemma_launch(q: int)
    requires
        0 <= q < 6,
    ensures
        cites_its_events(contract_at(q)) && peers_copy_only(contract_at(q)) && event_on_devices(
            frame(),
            event_at(q),
        ),
        event_launches_ok(offload().devices, frame(), event_at(q)),
{
    let (ds, f, k, e) = (offload().devices, frame(), contract_at(q), event_at(q));
    lemma_plan(q);
    assert forall|b: BufferId| #[trigger] event_touches(e, b) implies f.buffers.contains_key(b)
        && may_touch(e, buffer_device(f, b)) && slot_names(e, f, b) by {
        lemma_touches(q, b);
    }
    assert forall|b: BufferId| !#[trigger] event_states(e, b) by {
        lemma_names(q, b);
    }
    assert(cites_its_events(k));
    assert(!launches_span_devices(e)) by {
        reveal(launches_span_devices);
    }
    let l = e.launches[0];
    assert(launch_terms_static(l)) by {
        reveal(launch_terms_static);
    }
    assert forall|i: int, s: int|
        0 <= i < e.launches.len() && 0 <= s
            < e.launches[i].slots.len() implies match #[trigger] e.launches[i].slots[s] {
        ArgSlot::Ptr { buffer, .. } => event_accesses(e, buffer) && reaches(
            e.launches[i],
            buffer_device(f, buffer),
        ),
        ArgSlot::Scalar { .. } | ArgSlot::Null => true,
    } by {
        assert(i == 0 && l == launch_of(q));
        if s < 2 {
            let b = BufferId(
                (if s == 0 {
                    from_of(q)
                } else {
                    to_of(q)
                }) as nat,
            );
            assert(l.slots[s] == ptr_to(b.0 as int));
            lemma_names(q, b);
            lemma_touches(q, b);
        }
    }
    assert(event_launches_ok(ds, f, e)) by {
        reveal(event_launches_ok);
    }
}

proof fn lemma_launches()
    ensures
        events_touch_own_devices(offload()),
{
    let d = offload();
    lemma_plan(0);
    assert forall|q: int, u: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() implies cites_its_events(
        #[trigger] contract_of(d, q as nat, u),
    ) && peers_copy_only(contract_of(d, q as nat, u)) by {
        lemma_plan(q);
        lemma_launch(q);
    }
    assert forall|q: int, u: int, j: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
            d,
            q as nat,
            u,
        ).events.len() implies event_on_devices(
        d.plans[q].frame,
        #[trigger] contract_of(d, q as nat, u).events[j],
    ) && contract_of(d, q as nat, u).events[j].launches.len() > 0 && event_launches_ok(
        d.devices,
        d.plans[q].frame,
        contract_of(d, q as nat, u).events[j],
    ) by {
        lemma_plan(q);
        lemma_plan_event(q as nat, u, j);
        lemma_launch(q);
    }
}

/// The views of plan `q` stay in its two buffers.
proof fn lemma_in_frame(q: nat, a: Args, m: Mem)
    requires
        q < 6 && args_ok(offload(), q, a),
    ensures
        event_within_buffers(offload(), q, 0, 0, a, m),
{
    let (d, e, f) = (offload(), event_at(q as int), frame());
    lemma_plan(q as int);
    let (s, t) = (BufferId(from_of(q as int) as nat), BufferId(to_of(q as int) as nat));
    assert(f.buffers.contains_key(s) && f.buffers.contains_key(t));
    assert(a.base.contains_key(s) && a.base.contains_key(t));
    lemma_event_views(m, a, q as int);
    lemma_byte_view(m, a, from_of(q as int));
    lemma_byte_view(m, a, to_of(q as int));
    lemma_span(a, s);
    lemma_span(a, t);
    assert(e.reads.len() == 1 && e.reads[0] == byte_view(from_of(q as int)) && e.writes.len() == 1
        && e.writes[0] == byte_view(to_of(q as int)));
    assert forall|x: Addr| views_footprint(m, a, e.reads).contains(x) implies frame_bytes(
        d,
        q,
        a,
    ).contains(x) by {
        assert(buffer_bytes(a, f, s).contains(x));
    }
    assert forall|x: Addr| views_write_bytes(m, a, e.writes).contains(x) implies frame_bytes(
        d,
        q,
        a,
    ).contains(x) by {
        assert(buffer_bytes(a, f, t).contains(x));
    }
}

proof fn lemma_conflicts()
    ensures
        plan_accesses_safe(offload()),
{
    let d = offload();
    lemma_plan(0);
    assert(events_within_buffers(d)) by {
        assert forall|q: nat, u: int, j: int, a: Args, m: Mem|
            #![trigger event_within_buffers(d, q, u, j, a, m)]
            0 <= u < d.plans[q as int].units.len() && 0 <= j < contract_of(d, q, u).events.len()
                && args_ok(d, q, a) implies event_within_buffers(d, q, u, j, a, m) by {
            lemma_plan_event(q, u, j);
            lemma_in_frame(q, a, m);
        }
    }
    assert forall|q: nat, u: int, j: int, u2: int, j2: int|
        q < d.plans.len() implies !#[trigger] plan_unordered(d, q, u, j, u2, j2) by {
        if plan_event(d, q, u, j) && plan_event(d, q, u2, j2) {
            lemma_no_plan_order(q, u, j, u2, j2);
        }
    }
    reveal(plan_accesses_safe);
}

/// **The six plans are sealed.**
pub proof fn lemma_sealed()
    ensures
        seal_physical(offload()),
{
    let d = offload();
    lemma_plan(0);
    assert forall|c: ContractId| #[trigger]
        d.contracts.contains_key(c) implies d.contracts[c].events.len() == 1
        && d.contracts[c].events[0].preds.len() == 0 by {
        lemma_plan(c.0 as int);
    }
    assert forall|q: int| 0 <= q < d.plans.len() implies (#[trigger] d.plans[q]).units.len() == 1
        && d.plans[q].sync == ISet::<(nat, nat)>::empty() && d.contracts.contains_key(
        d.plans[q].units[0].contract,
    ) by {
        lemma_plan(q);
    }
    assert(plans_have_contracts(d) && plans_forward(d) && plans_closed(d));
    lemma_sources();
    lemma_facts_reach();
    lemma_no_values();
    lemma_devices();
    lemma_launches();
    lemma_conflicts();
    assert forall|q: nat, u: int, j: int| #[trigger]
        plan_event(d, q, u, j) && q < d.plans.len() implies contract_of(
        d,
        q,
        u,
    ).events[j].launches.len() == 1 && event_comm(contract_of(d, q, u).events[j]) is None by {
        lemma_plan(q as int);
        lemma_plan_event(q, u, j);
    }
    assert(joints_plain(d)) by {
        reveal(joints_plain);
    }
    assert(collectives_call_every_device(d)) by {
        reveal(one_launch_each);
        lemma_comms_whole(d, ISet::empty());
    }
}

// ---------------------------------------------------------------- The slot
proof fn lemma_host_names(q: nat, u: int, j: int, b: BufferId)
    requires
        q < 6,
    ensures
        names_host_buffer(offload(), q, u, j, b) <==> is_copy(q as int) && u == 0 && j == 0 && b.0
            == 1,
{
    let d = offload();
    reveal(names_host_buffer);
    lemma_plan(q as int);
    lemma_places();
    if b.0 < 4 {
        lemma_span(args(), b);
    }
    lemma_names(q as int, b);
    if plan_event(d, q, u, j) {
        lemma_plan_event(q, u, j);
    }
    if u == 0 && j == 0 {
        assert(plan_event(d, q, u, j));
    }
}

proof fn lemma_copies_only(q: nat)
    requires
        q < 6 && is_copy(q as int),
    ensures
        copies_only(offload(), q, BufferId(1), card(), q != 3),
{
    let (d, b) = (offload(), BufferId(1));
    reveal(copies_only);
    lemma_plan(q as int);
    lemma_places();
    lemma_host_names(q, 0, 0, b);
    assert forall|u: int, j: int| #[trigger] names_host_buffer(d, q, u, j, b) implies {
        let e = contract_of(d, q, u).events[j];
        driver_copy(d, e) && e.launches[0].device == card() && event_touches(e, b)
            && event_writes_buffer(e, b) == (q != 3) && (q != 3 || writes_device_buffer(d, q, e))
    } by {
        lemma_host_names(q, u, j, b);
        lemma_names(q as int, b);
        lemma_names(q as int, BufferId(2));
        lemma_span(args(), BufferId(2));
        assert(q == 3 ==> writes_device_buffer(d, q, event_at(3))) by {
            reveal(writes_device_buffer);
        }
    }
}

/// **The slot of plan 3 is a kept source**: plan 1 fills such a slot.
pub proof fn lemma_slot_kept()
    ensures
        kept_source(offload(), 3, BufferId(1)),
{
    let (d, b) = (offload(), BufferId(1));
    let s = ReadbackBuffer { dev: card(), q: 1, b };
    lemma_copies_only(1);
    lemma_copies_only(3);
    lemma_plan(1);
    lemma_plan(3);
    assert(same_size(d, 3, b, 1, b)) by {
        reveal(same_size);
        assert forall|a: Args, a2: Args| #[trigger]
            args_ok(d, 3, a) && #[trigger] args_ok(d, 1, a2) implies buffer_span(
            a,
            frame(),
            frame().buffers[b],
        ) == Some((0int, 1int)) && buffer_span(a2, frame(), frame().buffers[b]) == Some(
            (0int, 1int),
        ) by {
            lemma_span(a, b);
            lemma_span(a2, b);
        }
    }
    assert(can_run(d, 1)) by {
        reveal(can_run);
        lemma_args_fit(1);
    }
    assert(copies_fit(d, 3, b, s)) by {
        reveal(copies_fit);
    }
    reveal(kept_source);
}

/// **The host's buffer has one use in each plan.**
pub proof fn lemma_one_use()
    ensures
        host_buffers_have_one_use(offload()),
{
    let d = offload();
    lemma_plan(0);
    reveal(host_buffers_have_one_use);
    assert forall|q: nat, b: BufferId| q < d.plans.len() implies #[trigger] host_buffer_users(
        d,
        q,
        b,
    ) && host_buffer_one_use(d, q, b) by {
        lemma_slot_kept();
        assert(host_buffer_users(d, q, b)) by {
            reveal(host_buffer_users);
            assert forall|u: int, j: int| #[trigger] names_host_buffer(d, q, u, j, b) implies {
                let e = contract_of(d, q, u).events[j];
                &&& host_run(d, e) || driver_copy(d, e)
                &&& event_touches(e, b)
                &&& driver_copy(d, e) && !event_writes_buffer(e, b) ==> host_buffer_written(
                    d,
                    q,
                    b,
                    true,
                ) || kept_source(d, q, b)
            } by {
                lemma_host_names(q, u, j, b);
                lemma_copies_only(q);
                reveal(copies_only);
                assert(b == BufferId(1));
            }
        }
        assert(host_buffer_one_use(d, q, b)) by {
            reveal(host_buffer_one_use);
            assert forall|u: int, j: int, u2: int, j2: int|
                #![trigger names_host_buffer(d, q, u, j, b), names_host_buffer(d, q, u2, j2, b)]
                names_host_buffer(d, q, u, j, b) && names_host_buffer(d, q, u2, j2, b) implies u
                == u2 && j == j2 by {
                lemma_host_names(q, u, j, b);
                lemma_host_names(q, u2, j2, b);
            }
        }
    }
}

} // verus!
