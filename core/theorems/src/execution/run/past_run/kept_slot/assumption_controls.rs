//! **What the trusted assumption about kept slots says of runs that are written out**
//! (`kept_slots_truthful`, assumption `record-op`): the runs of `slot_run` in the table, of which
//! every condition of the assumption is proved here (`lemma_conditions`: sealed plans, arguments,
//! order, the rules about the logs). So the assumption speaks of each of them.
//!
//! | Run | What holds |
//! | --- | --- |
//! | out, back; or all five invocations; the card left the 7 that the uploads before the kernel send | our duties and the assumption (`lemma_the_honest_run_meets_both`) |
//! | the same, but the card left another byte in the slot, and those uploads send 7 | our duties, `kept_from` too, and the assumption refuses it (`lemma_other_bytes_are_refused_by_the_assumption_alone`) |
//! | all five invocations: a kernel with a false integer fact wrote 9 into the slot, and the last upload sends that 9 | our duties, `kept_from` too, and the assumption, which says nothing of that upload (`lemma_the_assumption_is_silent_after_a_false_fact`) |
use crate::execution::run::past_run::kept_slot::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{
    host_entries_own, host_works_in_views, kept_slots_truthful, HostWorkEntry,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::physical_safety::{op_entry_facts_hold, entry_facts_hold_below};

verus! {

// ---------------------------------------------------------------- The plans are sealed
/// `never` holds at no memory.
proof fn lemma_never(m: Mem, args: Args)
    ensures
        !holds(no_codecs(), m, args, IMap::empty(), never(), IMap::empty()),
{
    let (f, pt) = (never(), Seq::<int>::empty());
    lemma_const_linear(m, args, pt, -1);
    assert(in_box(args, pt, f->AllHold_rank, f->AllHold_bounds));
    assert(guards_hold(m, args, pt, f->AllHold_guards));
}

/// No event of a plan stands before another.
proof fn lemma_no_plan_order(q: nat, u: int, j: int, u2: int, j2: int)
    requires
        q < 3 && plan_event(offload_and_restore(), q, u, j) && plan_event(
            offload_and_restore(),
            q,
            u2,
            j2,
        ),
    ensures
        !plan_hb(offload_and_restore(), q, u, j, u2, j2) && !plan_unordered(
            offload_and_restore(),
            q,
            u,
            j,
            u2,
            j2,
        ),
{
    lemma_in(q as int);
    lemma_event(q, u, j);
    lemma_event(q, u2, j2);
}

/// The one fact that an event asks is an entry fact of its plan.
proof fn lemma_sources()
    ensures
        int_facts_sourced(offload_and_restore()),
{
    let d = offload_and_restore();
    lemma_in(0);
    assert forall|q: nat, args: Args, u: int, j: int, f: int|
        q < d.plans.len() && args_ok(d, q, args) && plan_event(d, q, u, j) && 0 <= f < contract_of(
            d,
            q,
            u,
        ).events[j].int_pre.len() implies #[trigger] int_fact_sourced(d, q, args, u, j, f) by {
        lemma_event(q, u, j);
        lemma_in(q as int);
        assert(q == 2 && f == 0);
        let s = IntFactSource::Entry(0);
        assert(d.plans[2].entry[0] == never() && wild_event().int_pre[0] == never());
        assert(int_fact_source_valid(d, q, u, j, never(), s));
        assert forall|u3: int, j3: int|
            plan_event(d, q, u3, j3) implies !#[trigger] may_run_between(d, q, u3, j3, u, j, s) by {
            lemma_no_plan_order(q, u3, j3, u, j);
        }
        assert(no_writer_between(d, q, args, u, j, never(), s));
    }
    assert forall|q: nat| q < d.plans.len() implies (#[trigger] d.plans[q as int]).exit.len()
        == 0 by {
        lemma_in(q as int);
    }
}

/// An invocation of such a plan has one event, and an invocation of plan 2 began where `never`
/// held, so there is none.
proof fn lemma_facts_reach()
    ensures
        reaching_defs_int_ok(offload_and_restore()),
{
    let d = offload_and_restore();
    lemma_in(0);
    assert forall|st: PlanInvocation| #[trigger]
        invocation_shape_ok(d, st) && invocation_args_ok(d, st) && int_entry_holds(
            d,
            st,
        ) implies events_int_pre(d, st) && int_exit_holds(d, st) by {
        lemma_in(st.plan as int);
        if st.plan == 2 {
            assert(d.plans[2].entry[0] == never());
            assert(int_fact_holds(invocation_entry(st), st.args, never()));
            lemma_never(invocation_entry(st), st.args);
        }
        assert forall|u: int, j: int|
            0 <= u < st.units.len() && 0 <= j < st.units[u].events.len() implies ints_hold(
            contract_of(d, st.plan, u).events[j].int_pre,
            (#[trigger] st.units[u].events[j]).m0,
            st.args,
        ) by {
            assert(u == 0 && st.units[u].events.len() == contract_of(d, st.plan, u).events.len());
            assert(j == 0 && event_in(st.plan as int).int_pre.len() == 0);
        }
    }
}

/// No plan takes or gives a value.
proof fn lemma_no_value(st: PlanInvocation, cx: CodecEnv, env: Env)
    requires
        st.plan < 3 && st.units.len() == 1,
    ensures
        producers_first(offload_and_restore(), st) && unit_inputs_stored(
            cx,
            offload_and_restore(),
            st,
            env,
            0,
        ) && exit_holds(cx, offload_and_restore(), st, env),
{
    let d = offload_and_restore();
    lemma_in(st.plan as int);
    assert forall|u: int| 0 <= u < 1 implies (#[trigger] contract_of(d, st.plan, u)).inputs.len()
        == 0 by {
        assert(u == 0);
    }
}

/// What `reaching_values_ok` asks of one invocation of such a plan.
proof fn lemma_no_value_run(w: EvaluationContext, st: PlanInvocation, env: Env)
    requires
        reach_premises(offload_and_restore(), w, st, env),
    ensures
        producers_first(offload_and_restore(), st),
        forall|u: int|
            0 <= u < st.units.len() && #[trigger] outputs_before(
                w.codecs,
                offload_and_restore(),
                st,
                env,
                u,
            ) ==> unit_inputs_stored(w.codecs, offload_and_restore(), st, env, u),
        exit_holds(w.codecs, offload_and_restore(), st, env),
{
    hide(offload_and_restore);
    lemma_in(0);
    lemma_in(st.plan as int);
    lemma_no_value(st, w.codecs, env);
}

proof fn lemma_no_values()
    ensures
        reaching_values_ok(offload_and_restore()),
{
    hide(offload_and_restore);
    let d = offload_and_restore();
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
        devices_ok(offload_and_restore()),
{
    let d = offload_and_restore();
    let ds = d.devices;
    lemma_in(0);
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
        lemma_in(q);
        lemma_event(q as nat, u, j);
        assert(l == 0);
    }
    assert forall|q: int, a: AllocId|
        0 <= q < d.plans.len() && #[trigger] d.plans[q].frame.allocs.contains_key(
            a,
        ) implies d.plans[q].frame.allocs[a].device.0 < ds.len() by {
        lemma_in(q);
    }
    reveal(devices_ok);
}

/// What the event of plan `q` touches it may touch: the card's byte by its launch, the slot by the
/// peer.
proof fn lemma_touches(q: int, b: BufferId)
    requires
        0 <= q < 3,
    ensures
        event_touches(event_in(q), b) <==> q != 2 && b.0 < 2,
        !event_states(event_in(q), b),
        event_touches(event_in(q), b) ==> copy_frame().buffers.contains_key(b) && may_touch(
            event_in(q),
            buffer_device(copy_frame(), b),
        ) && reaches(event_in(q).launches[0], buffer_device(copy_frame(), b)),
        event_touches(event_in(q), b) ==> slot_names(event_in(q), copy_frame(), b)
            && event_accesses(event_in(q), b),
{
    let (e, f) = (event_in(q), copy_frame());
    lemma_in(q);
    if q == 2 {
        lemma_wild_names(b);
    } else {
        lemma_names(q, b);
    }
    if event_touches(e, b) {
        let l = e.launches[0];
        assert(l == copy_launch(q));
        assert(launched_on(e, one_card()));
        assert(f.buffers[b].alloc == AllocId(b.0) && buffer_device(f, b) == byte_place(
            b.0 as int,
        ).device);
        assert(reaches(l, buffer_device(f, b)));
        let s: int = if b.0 == q {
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
            if b.0 == q {
                assert(e.reads[0] == byte_view(q) && e.reads[0].cells[0].buffer == b);
            } else {
                assert(e.writes[0] == byte_view(1 - q) && e.writes[0].write_units[0].buffer == b);
            }
        }
    }
}

proof fn lemma_launch(q: int)
    requires
        0 <= q < 3,
    ensures
        cites_its_events(contract_in(q)) && peers_copy_only(contract_in(q)) && event_on_devices(
            copy_frame(),
            event_in(q),
        ),
        event_launches_ok(offload_and_restore().devices, copy_frame(), event_in(q)),
{
    let (ds, f, k, e) = (offload_and_restore().devices, copy_frame(), contract_in(q), event_in(q));
    lemma_in(q);
    assert forall|b: BufferId| #[trigger] event_touches(e, b) implies f.buffers.contains_key(b)
        && may_touch(e, buffer_device(f, b)) && slot_names(e, f, b) by {
        lemma_touches(q, b);
    }
    assert forall|b: BufferId| !#[trigger] event_states(e, b) by {
        lemma_touches(q, b);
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
        assert(i == 0 && q != 2 && l == copy_launch(q));
        if s < 2 {
            let b = BufferId(
                (if s == 0 {
                    q
                } else {
                    1 - q
                }) as nat,
            );
            assert(l.slots[s] == ptr_to(b.0 as int));
            lemma_touches(q, b);
        }
    }
    assert(event_launches_ok(ds, f, e)) by {
        reveal(event_launches_ok);
    }
}

proof fn lemma_launches()
    ensures
        events_touch_own_devices(offload_and_restore()),
{
    let d = offload_and_restore();
    lemma_in(0);
    assert forall|q: int, u: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() implies cites_its_events(
        #[trigger] contract_of(d, q as nat, u),
    ) && peers_copy_only(contract_of(d, q as nat, u)) by {
        lemma_in(q);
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
        lemma_in(q);
        lemma_event(q as nat, u, j);
        lemma_launch(q);
    }
}

/// The views of plan `q` stay in its two buffers.
proof fn lemma_in_frame(q: nat, args: Args, m: Mem)
    requires
        q < 3 && args_ok(offload_and_restore(), q, args),
    ensures
        event_within_buffers(offload_and_restore(), q, 0, 0, args, m),
{
    let (d, e, f) = (offload_and_restore(), event_in(q as int), copy_frame());
    lemma_in(q as int);
    if q != 2 {
        let (a, b) = (BufferId(q), BufferId((1 - q) as nat));
        assert(f.buffers.contains_key(BufferId(0)) && f.buffers.contains_key(BufferId(1)));
        assert(args.base.contains_key(a) && args.base.contains_key(b));
        lemma_byte_view(m, args, q as int);
        lemma_byte_view(m, args, 1 - q);
        lemma_span(args, a);
        lemma_span(args, b);
        assert(e.reads.len() == 1 && e.reads[0] == byte_view(q as int) && e.writes.len() == 1
            && e.writes[0] == byte_view(1 - q));
        assert forall|x: Addr| views_footprint(m, args, e.reads).contains(x) implies frame_bytes(
            d,
            q,
            args,
        ).contains(x) by {
            assert(buffer_bytes(args, f, a).contains(x));
        }
        assert forall|x: Addr| views_write_bytes(m, args, e.writes).contains(x) implies frame_bytes(
            d,
            q,
            args,
        ).contains(x) by {
            assert(buffer_bytes(args, f, b).contains(x));
        }
    }
}

proof fn lemma_conflicts()
    ensures
        plan_accesses_safe(offload_and_restore()),
{
    let d = offload_and_restore();
    lemma_in(0);
    assert(events_within_buffers(d)) by {
        assert forall|q: nat, u: int, j: int, args: Args, m: Mem|
            #![trigger event_within_buffers(d, q, u, j, args, m)]
            0 <= u < d.plans[q as int].units.len() && 0 <= j < contract_of(d, q, u).events.len()
                && args_ok(d, q, args) implies event_within_buffers(d, q, u, j, args, m) by {
            lemma_event(q, u, j);
            lemma_in_frame(q, args, m);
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

/// **The three plans are sealed.**
proof fn lemma_sealed()
    ensures
        seal_physical(offload_and_restore()),
{
    let d = offload_and_restore();
    lemma_in(0);
    assert forall|c: ContractId| #[trigger]
        d.contracts.contains_key(c) implies d.contracts[c].events.len() == 1
        && d.contracts[c].events[0].preds.len() == 0 by {
        lemma_in(c.0 as int);
    }
    assert forall|q: int| 0 <= q < d.plans.len() implies (#[trigger] d.plans[q]).units.len() == 1
        && d.plans[q].sync == ISet::<(nat, nat)>::empty() && d.contracts.contains_key(
        d.plans[q].units[0].contract,
    ) by {
        lemma_in(q);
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
        lemma_in(q as int);
        lemma_event(q, u, j);
    }
    assert(joints_plain(d)) by {
        reveal(joints_plain);
    }
    assert(collectives_call_every_device(d)) by {
        reveal(one_launch_each);
        lemma_comms_whole(d, ISet::empty());
    }
}

// ---------------------------------------------------------------- The invocations' arguments, the
// order and the conditions
proof fn lemma_step_args(q: nat)
    requires
        q < 3,
    ensures
        args_ok(offload_and_restore(), q, copy_args()) && writes_apart(
            offload_and_restore(),
            q,
            copy_args(),
        ) && bases_aligned(copy_args(), copy_frame(), offload_and_restore().devices),
{
    let (d, k, args) = (offload_and_restore(), contract_in(q as int), copy_args());
    lemma_in(q as int);
    lemma_args_fit(q);
    assert(writes_apart(d, q, args)) by {
        reveal(writes_apart);
        assert forall|b: BufferId| #[trigger] unit_touches(k, b) implies b.0 < 2 by {
            reveal(unit_touches);
            lemma_touches(q as int, b);
        }
        assert forall|b: BufferId| #[trigger] events_write(k, b) implies b.0 < 2 by {
            let (j, w) = choose|j: int, w: int|
                0 <= j < k.events.len() && 0 <= w < k.events[j].writes.len() && cells_in(
                    #[trigger] k.events[j].writes[w].write_units,
                    b,
                );
            assert(j == 0 && w == 0 && q != 2 && k.events[0].writes[0] == byte_view(1 - q));
        }
        lemma_span(args, BufferId(0));
        lemma_span(args, BufferId(1));
        assert forall|b1: BufferId, b2: BufferId|
            b1.0 < 2 && b2.0 < 2 && b1 != b2 implies #[trigger] buffer_bytes(
            args,
            copy_frame(),
            b1,
        ).disjoint(#[trigger] buffer_bytes(args, copy_frame(), b2)) by {
            assert((b1 == BufferId(0) && b2 == BufferId(1)) || (b1 == BufferId(1) && b2 == BufferId(
                0,
            )));
        }
    }
    assert(bases_aligned(args, copy_frame(), d.devices)) by {
        reveal(bases_aligned);
        assert(is_host(d.devices, DeviceId(0)));
    }
}

/// The arguments and the frame of every invocation.
proof fn lemma_invocation(n: nat, seen: bool, left: u8, k: int)
    requires
        0 <= k < n,
    ensures
        ({
            let (d, r) = (offload_and_restore(), slot_run(n, seen, left));
            &&& r.invocations[k].args == copy_args() && d.plans[r.invocations[k].plan as int].frame
                == copy_frame()
            &&& invocation_args_ok(d, r.invocations[k]) && bases_aligned(
                copy_args(),
                copy_frame(),
                d.devices,
            )
        }),
{
    let r = slot_run(n, seen, left);
    assert(r.invocations[k] == copy_invocation(k, left));
    lemma_in(copied_from(k));
    lemma_step_args(copied_from(k) as nat);
}

proof fn lemma_addresses(n: nat, seen: bool, left: u8)
    ensures
        addresses_apart(offload_and_restore(), slot_run(n, seen, left)),
{
    let (d, r, args) = (offload_and_restore(), slot_run(n, seen, left), copy_args());
    assert forall|b: BufferId, x: Addr| #[trigger]
        buffer_bytes(args, copy_frame(), b).contains(x) implies x == byte_place(0) || x
        == byte_place(1) by {
        assert(args.base.contains_key(b));
        lemma_span(args, b);
    }
    reveal(addresses_apart);
    assert forall|k: int, k2: int, b: BufferId, b2: BufferId, x: Addr, y: Addr|
        0 <= k < r.invocations.len() && 0 <= k2 < r.invocations.len() && #[trigger] buffer_bytes(
            r.invocations[k].args,
            d.plans[r.invocations[k].plan as int].frame,
            b,
        ).contains(x) && #[trigger] buffer_bytes(
            r.invocations[k2].args,
            d.plans[r.invocations[k2].plan as int].frame,
            b2,
        ).contains(y) && x.device != y.device implies x.offset != y.offset by {
        lemma_invocation(n, seen, left, k);
        lemma_invocation(n, seen, left, k2);
    }
}

/// The card's byte lies in memory that the backend gave.
proof fn lemma_given(n: nat, seen: bool, left: u8)
    ensures
        buffers_aligned_in_allocations(offload_and_restore(), slot_run(n, seen, left)),
{
    let (d, r, args) = (offload_and_restore(), slot_run(n, seen, left), copy_args());
    lemma_span(args, BufferId(0));
    assert(in_one_allocation(r, one_card(), 256, 257)) by {
        reveal(in_one_allocation);
        assert(r.given[0].0 == one_card());
    }
    assert(is_host(d.devices, DeviceId(0)));
    reveal(buffers_aligned_in_allocations);
    assert forall|k: int| 0 <= k < r.invocations.len() implies bases_aligned(
        #[trigger] r.invocations[k].args,
        d.plans[r.invocations[k].plan as int].frame,
        d.devices,
    ) by {
        lemma_invocation(n, seen, left, k);
    }
    assert forall|k: int, b: BufferId|
        0 <= k < r.invocations.len() && #[trigger] is_placed_device_buffer(d, r, k, b) implies ({
        let f = d.plans[r.invocations[k].plan as int].frame;
        let (a, e) = buffer_span(r.invocations[k].args, f, f.buffers[b])->Some_0;
        in_one_allocation(
            r,
            r.invocations[k].args.base[b].device,
            r.invocations[k].args.base[b].offset,
            r.invocations[k].args.base[b].offset + (e - a),
        )
    }) by {
        lemma_invocation(n, seen, left, k);
        assert(b == BufferId(0) || b == BufferId(1));
        assert(copy_frame().allocs[AllocId(1)].device == DeviceId(0));
        assert(b == BufferId(0) && args.base[b] == byte_place(0));
    }
}

proof fn lemma_steps_args(n: nat, seen: bool, left: u8)
    ensures
        invocations_args_ok(offload_and_restore(), slot_run(n, seen, left)),
{
    let (d, r) = (offload_and_restore(), slot_run(n, seen, left));
    assert forall|k: int| 0 <= k < r.invocations.len() implies invocation_args_ok(
        d,
        #[trigger] r.invocations[k],
    ) by {
        lemma_invocation(n, seen, left, k);
    }
    lemma_addresses(n, seen, left);
    lemma_given(n, seen, left);
}

/// The stream orders the invocations.
proof fn lemma_before(n: nat, seen: bool, left: u8, i: int, j: int)
    requires
        0 <= i < j < n,
    ensures
        hb(
            offload_and_restore(),
            run_fences(slot_run(n, seen, left)),
            slot_run(n, seen, left).trace,
            i,
            j,
        ),
{
    let (d, r) = (offload_and_restore(), slot_run(n, seen, left));
    let ops = r.trace.ops;
    lemma_waits(n, seen, left, copy_ref(i), one_card(), copy_ref(j), one_card());
    assert(op_ref(ops[i]) == copy_ref(i) && op_ref(ops[j]) == copy_ref(j));
    assert(run_fences(r).contains((copy_ref(i), copy_ref(j)))) by {
        reveal(run_fences);
        reveal(submitted_waits);
        let p = (copy_ref(i), copy_ref(j));
        assert(waits_for(r.logs, (p.0, one_card()), (p.1, one_card())));
        assert(submitted_waits(r.logs).contains(p));
    }
    let path = seq![i, j];
    assert(path.len() == 2 && path[0] == i && path[1] == j && path.last() == j);
    assert forall|k: int| #![trigger path[k]] 0 <= k < path.len() - 1 implies hb_edge(
        d,
        run_fences(r),
        ops[path[k]],
        ops[path[k + 1]],
    ) by {
        assert(k == 0);
    }
}

/// **Every condition of the assumption holds of these runs**, whatever the card left in the slot,
/// and whatever is said of host work: there is none.
proof fn lemma_conditions(n: nat, seen: bool, left: u8, ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        n <= 2 || (n <= 5 && seen),
    ensures
        engine_duties(offload_and_restore(), slot_run(n, seen, left)),
        forall|m: int| #[trigger]
            unordered_ops_apart_before(
                offload_and_restore(),
                past_run(offload_and_restore(), slot_run(n, seen, left)),
                m,
            ),
        host_buffers_have_one_use(offload_and_restore()),
        host_entries_own(offload_and_restore(), slot_run(n, seen, left)),
        host_works_in_views(offload_and_restore(), slot_run(n, seen, left), ran),
{
    let (d, r) = (offload_and_restore(), slot_run(n, seen, left));
    lemma_all_rules(n, seen, left);
    lemma_steps_args(n, seen, left);
    lemma_sealed();
    lemma_param_facts(d, r);
    assert(contracts_apart(d, past_run(d, r))) by {
        reveal(contracts_apart);
        assert forall|i: int, i2: int| 0 <= i < n && 0 <= i2 < n implies !#[trigger] ops_unordered(
            d,
            past_run(d, r),
            i,
            i2,
        ) by {
            lemma_past_hb(d, r, i, i2);
            lemma_past_hb(d, r, i2, i);
            if i < i2 {
                lemma_before(n, seen, left, i, i2);
            }
            if i2 < i {
                lemma_before(n, seen, left, i2, i);
            }
        }
    }
    lemma_unordered_ops_apart_before(d, past_run(d, r));
    lemma_admitted();
    assert(!is_host(d.devices, one_card()));
    lemma_log(n, seen, left);
    lemma_one_stream(d, r, 0);
    assert(host_entries_own(d, r)) by {
        reveal(host_entries_own);
    }
    assert(host_works_in_views(d, r, ran)) by {
        reveal(host_works_in_views);
    }
}

// ---------------------------------------------------------------- What the assumption reads of
// them
/// The readback's own past left `left` in the slot.
proof fn lemma_left(n: nat, seen: bool, left: u8)
    requires
        0 < n,
    ensures
        ({
            let m = past_run(offload_and_restore(), slot_run(n, seen, left)).trace.ops[0].event.m1;
            m.bytes.contains_key(byte_place(1)) && m.bytes[byte_place(1)] == left
        }),
{
    let (d, r) = (offload_and_restore(), slot_run(n, seen, left));
    assert(r.trace.ops[0] == copy_op(0, left));
    assert(past_run(d, r).trace.ops[0] == past_op(d, r, 0));
    assert(byte_range(byte_place(1), 1).contains(byte_place(1)));
    assert(copy_step(0, left).stores.contains(byte_place(1)));
}

/// No fact is false up to the kernel, and the kernel's is.
proof fn lemma_cut(n: nat, seen: bool, left: u8, m: int)
    requires
        0 <= m <= n,
    ensures
        entry_facts_hold_below(
            offload_and_restore(),
            past_run(offload_and_restore(), slot_run(n, seen, left)),
            m,
        ) <==> m <= 3,
{
    let (d, r) = (offload_and_restore(), slot_run(n, seen, left));
    let p = past_run(d, r);
    reveal(entry_facts_hold_below);
    assert forall|i: int| 0 <= i < n implies (#[trigger] op_entry_facts_hold(d, p, i) <==> i
        != 3) by {
        assert(r.trace.ops[i] == copy_op(i, left) && p.trace.ops[i] == past_op(d, r, i));
        lemma_in(copied_from(i));
        if i == 3 {
            assert(wild_event().int_pre[0] == never());
            lemma_never(p.trace.ops[3].event.m0, r.invocations[3].args);
        }
    }
    if m > 3 {
        assert(!op_entry_facts_hold(d, p, 3));
    }
}

/// The part of invocation `k` had ended before op `m` started exactly if `k` is below `m`, or `m`
/// is the end of the trace.
proof fn lemma_part_before(n: nat, seen: bool, left: u8, k: int, m: int)
    requires
        0 <= k < n && 0 <= m <= n,
    ensures
        part_before(offload_and_restore(), slot_run(n, seen, left), k, one_card(), m) <==> m == n
            || k < m,
{
    let (d, r) = (offload_and_restore(), slot_run(n, seen, left));
    lemma_ref(n, seen, left, k);
    lemma_in(copied_from(k));
    assert(r.trace.ops[k] == copy_op(k, left) && op_ref(r.trace.ops[k]) == copy_ref(k));
    assert(ev_of(d, r, k) == event_in(copied_from(k)));
    if m < n {
        if k < m {
            lemma_before(n, seen, left, k, m);
        }
        reveal(run_fences);
        if hb(d, run_fences(r), r.trace, k, m) {
            lemma_not_after(n, seen, left, k, m);
        }
    }
}

/// An upload out of the slot is one of the invocations 1, 2 and 4, and invocation 0 filled its
/// slot.
proof fn lemma_who(n: nat, seen: bool, left: u8, at: (int, int), from: (int, int), dev: DeviceId)
    requires
        ({
            let (d, r) = (offload_and_restore(), slot_run(n, seen, left));
            &&& 0 <= at.1 < n && 0 <= from.1 < n
            &&& kept_upload(d, r, dev, at.0, op_ref(r.trace.ops[at.1])) && kept_from(
                d,
                r,
                dev,
                (at.0, op_ref(r.trace.ops[at.1])),
                (from.0, op_ref(r.trace.ops[from.1])),
            )
        }),
    ensures
        dev == one_card() && at.0 == at.1 && at.1 > 0 && at.1 != 3 && from == (0int, 0int),
{
    let (d, r) = (offload_and_restore(), slot_run(n, seen, left));
    let (k, k0) = (at.1, from.1);
    assert(op_ref(r.trace.ops[k]) == copy_ref(k) && op_ref(r.trace.ops[k0]) == copy_ref(k0));
    lemma_log(n, seen, left);
    lemma_up(n, seen, left, k);
    lemma_bytes(n, seen, left, k);
    lemma_bytes(n, seen, left, k0);
    reveal(kept_upload);
    reveal(kept_from);
    reveal(filled_by);
    assert(byte_range(byte_place(1), 1).contains(byte_place(1)) && !byte_range(
        byte_place(0),
        1,
    ).contains(byte_place(1)));
}

// ---------------------------------------------------------------- The three controls
/// **The honest run meets both**: our duties, and the assumption, whose conditions hold, so it
/// speaks. The run is out and back, or all five invocations.
proof fn lemma_the_honest_run_meets_both(
    n: nat,
    seen: bool,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
)
    requires
        n == 2 || (n == 5 && seen),
    ensures
        engine_duties(offload_and_restore(), slot_run(n, seen, 7)),
        kept_upload(offload_and_restore(), slot_run(n, seen, 7), one_card(), 1, copy_ref(1)),
        sent_what_was_left(
            slot_run(n, seen, 7).logs[one_card()][1],
            past_run(offload_and_restore(), slot_run(n, seen, 7)).trace.ops[0].event.m1,
        ),
        kept_slots_truthful(offload_and_restore(), slot_run(n, seen, 7), ran),
{
    let (d, r) = (offload_and_restore(), slot_run(n, seen, 7));
    let p = past_run(d, r);
    lemma_conditions(n, seen, 7, ran);
    lemma_kept_upload(n, seen, 7, 1);
    lemma_left(n, seen, 7);
    lemma_log(n, seen, 7);
    assert(r.logs[one_card()][1] == copy_entry(1, seen));
    lemma_sent_left(1, seen, p.trace.ops[0].event.m1);
    reveal(kept_slots_truthful);
    assert forall|i: int, i0: int, dev: DeviceId, k: int, k0: int, m: int|
        #![trigger part_before(d, r, i, dev, m), kept_from(d, r, dev, (k, op_ref(r.trace.ops[i])), (k0, op_ref(r.trace.ops[i0])))]
        part_before(d, r, i, dev, m) && entry_facts_hold_below(d, p, m)
            && unordered_ops_apart_before(d, p, m) && 0 <= i0 < i && kept_upload(
            d,
            r,
            dev,
            k,
            op_ref(r.trace.ops[i]),
        ) && kept_from(
            d,
            r,
            dev,
            (k, op_ref(r.trace.ops[i])),
            (k0, op_ref(r.trace.ops[i0])),
        ) implies sent_what_was_left(r.logs[dev][k], p.trace.ops[i0].event.m1) by {
        lemma_who(n, seen, 7, (k, i), (k0, i0), dev);
        lemma_part_before(n, seen, 7, i, m);
        lemma_cut(n, seen, 7, m);
        assert(r.logs[one_card()][i] == copy_entry(i, seen));
        lemma_sent_left(i, seen, p.trace.ops[0].event.m1);
    }
}

/// **Other bytes in the slot are refused by the assumption alone**: every duty of ours is kept and
/// the upload is a right one by its log (`kept_from`), but the card left `left` and 7 went up. In
/// the run with the kernel too: the first two uploads had ended before it started, so the
/// assumption still speaks of them.
proof fn lemma_other_bytes_are_refused_by_the_assumption_alone(
    n: nat,
    seen: bool,
    left: u8,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
)
    requires
        n == 2 || (n == 5 && seen),
        left != 7,
    ensures
        engine_duties(offload_and_restore(), slot_run(n, seen, left)),
        kept_upload(offload_and_restore(), slot_run(n, seen, left), one_card(), 1, copy_ref(1)),
        kept_from(
            offload_and_restore(),
            slot_run(n, seen, left),
            one_card(),
            (1, copy_ref(1)),
            (0, copy_ref(0)),
        ),
        !kept_slots_truthful(offload_and_restore(), slot_run(n, seen, left), ran),
{
    let (d, r) = (offload_and_restore(), slot_run(n, seen, left));
    let (p, m) = (
        past_run(d, r),
        if n == 2 {
            2int
        } else {
            3int
        },
    );
    lemma_conditions(n, seen, left, ran);
    lemma_kept_upload(n, seen, left, 1);
    lemma_kept_from(n, seen, left, 1);
    lemma_left(n, seen, left);
    lemma_log(n, seen, left);
    assert(r.logs[one_card()][1] == copy_entry(1, seen));
    lemma_sent_left(1, seen, p.trace.ops[0].event.m1);
    lemma_part_before(n, seen, left, 1, m);
    lemma_cut(n, seen, left, m);
    assert(op_ref(r.trace.ops[1]) == copy_ref(1) && op_ref(r.trace.ops[0]) == copy_ref(0));
    assert(part_before(d, r, 1, one_card(), m) && kept_from(
        d,
        r,
        one_card(),
        (1, op_ref(r.trace.ops[1])),
        (0, op_ref(r.trace.ops[0])),
    ));
    reveal(kept_slots_truthful);
}

/// **After a call with a false integer fact the assumption is silent**: the kernel, whose contract
/// names no byte, wrote the slot, and the last upload sent what stood there then and not what the
/// readback left. All our duties are kept, and the assumption holds: it asks nothing of that
/// upload, since no `n` that comes after it is free of the false fact.
proof fn lemma_the_assumption_is_silent_after_a_false_fact(
    ran: IMap<(DeviceId, int), HostWorkEntry>,
)
    ensures
        ({
            let (d, r) = (offload_and_restore(), slot_run(5, true, 7));
            let p = past_run(d, r);
            &&& engine_duties(d, r)
            &&& r.trace.ops[3].event.stores.contains(byte_place(1)) && event_write_bytes(
                d,
                r,
                copy_ref(3),
            ) == ISet::<Addr>::empty() && !op_entry_facts_hold(d, p, 3)
            &&& kept_upload(d, r, one_card(), 4, copy_ref(4)) && kept_from(
                d,
                r,
                one_card(),
                (4, copy_ref(4)),
                (0, copy_ref(0)),
            )
            &&& !sent_what_was_left(r.logs[one_card()][4], p.trace.ops[0].event.m1)
            &&& forall|m: int| #[trigger]
                part_before(d, r, 4, one_card(), m) ==> !entry_facts_hold_below(d, p, m)
            &&& kept_slots_truthful(d, r, ran)
        }),
{
    let (d, r) = (offload_and_restore(), slot_run(5, true, 7));
    let p = past_run(d, r);
    lemma_the_honest_run_meets_both(5, true, ran);
    lemma_kept_upload(5, true, 7, 4);
    lemma_kept_from(5, true, 7, 4);
    lemma_bytes(5, true, 7, 3);
    assert(r.trace.ops[3] == copy_op(3, 7) && byte_range(byte_place(1), 1).contains(byte_place(1)));
    lemma_left(5, true, 7);
    lemma_log(5, true, 7);
    assert(r.logs[one_card()][4] == copy_entry(4, true));
    lemma_sent_left(4, true, p.trace.ops[0].event.m1);
    lemma_cut(5, true, 7, 3);
    lemma_cut(5, true, 7, 4);
    assert(!op_entry_facts_hold(d, p, 3)) by {
        reveal(entry_facts_hold_below);
    }
    assert forall|m: int| #[trigger]
        part_before(d, r, 4, one_card(), m) implies !entry_facts_hold_below(d, p, m) by {
        lemma_part_before(5, true, 7, 4, m);
        lemma_cut(5, true, 7, m);
    }
}

} // verus!
