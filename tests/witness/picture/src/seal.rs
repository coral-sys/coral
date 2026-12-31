//! **The deployment is sealed** (`lemma_sealed`: `seal_physical`), which every assumption about a
//! device asks first. Nothing is taken as given.
use crate::{data::*, events::*, reach::*, views::*};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::event_writes_buffer;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::*;
use vstd::prelude::*;

verus! {

/// What a contract reads for itself, its launches read; what it stores, they write.
proof fn lemma_cites(c: nat)
    requires
        c < n_calls(),
    ensures
        cites_its_events(contract(c)) && peers_copy_only(contract(c)),
{
    let k = contract(c);
    assert(k.events[0] == call(c));
    assert forall|b: BufferId| #[trigger] contract_cites(k, b) implies events_read(k, b) by {
        assert(!affine_uses_buffer(k.items, b));
        assert forall|o: int| 0 <= o < k.outputs.len() implies !output_loads(
            #[trigger] k.outputs[o],
            b,
        ) by {
            lemma_view_buffer(output_at(c), b);
        }
        assert forall|n: int| 0 <= n < k.body.len() implies !affine_uses_buffer(
            (#[trigger] k.body[n]).len,
            b,
        ) by {}
        let p = choose|p: int| 0 <= p < k.inputs.len() && port_loads(#[trigger] k.inputs[p], b);
        assert(port_loads(k.inputs[p], b));
        assert(k.inputs[p].view == call(c).reads[p]);
        assert(view_touches(k.events[0].reads[p], b));
    }
    assert forall|p: int, b: BufferId|
        0 <= p < k.inputs.len() && #[trigger] cells_in(
            k.inputs[p].view.cells,
            b,
        ) implies events_read(k, b) by {
        assert(port_loads(k.inputs[p], b));
        assert(contract_cites(k, b));
    }
    assert forall|b: BufferId| #[trigger] contract_stores(k, b) implies events_write(k, b) by {
        assert(k.outputs[0].view == call(c).writes[0]);
        assert(cells_in(k.events[0].writes[0].write_units, b));
    }
    assert forall|j: int, l: int|
        0 <= j < k.events.len() && 0 <= l < k.events[j].launches.len() && (
        #[trigger] k.events[j].launches[l]).peer is Some implies k.body.len() == 0 by {
        assert(k.events[j].launches[l] == launch_of(c));
    }
}

/// A call touches memory of its own row and of its peer's, and each launch is handed its buffers.
proof fn lemma_on_devices(c: nat)
    requires
        c < n_calls(),
    ensures
        event_on_devices(frame(), call(c)) && event_launches_ok(devices(), frame(), call(c)),
{
    let (e, f) = (call(c), frame());
    lemma_launch(c);
    assert forall|b: BufferId| #[trigger] event_touches(e, b) implies f.buffers.contains_key(b)
        && may_touch(e, buffer_device(f, b)) by {
        lemma_touches(c, b);
        lemma_uses(c, b.0);
    }
    assert forall|b: BufferId| !#[trigger] event_states(e, b) by {
        lemma_touches(c, b);
    }
    reveal(event_launches_ok);
    assert(!launches_span_devices(e)) by {
        reveal(launches_span_devices);
    }
    if c < 6 {
        lemma_slots(c);
        assert(launch_terms_static(launch_of(c))) by {
            reveal(launch_terms_static);
        }
        assert forall|s: int| 0 <= s < launch_of(c).slots.len() implies match #[trigger] launch_of(
            c,
        ).slots[s] {
            ArgSlot::Ptr { buffer, .. } => event_accesses(e, buffer) && reaches(
                launch_of(c),
                buffer_device(f, buffer),
            ),
            ArgSlot::Scalar { .. } | ArgSlot::Null => true,
        } by {
            if let ArgSlot::Ptr { buffer, .. } = launch_of(c).slots[s] {
                lemma_touches(c, buffer);
                lemma_uses(c, buffer.0);
            }
        }
        assert forall|b: BufferId| #[trigger] event_touches(e, b) implies slot_names(e, f, b) by {
            lemma_touches(c, b);
            lemma_uses(c, b.0);
            reveal(slot_names);
            let s = choose|s: int|
                0 <= s <= n_in(c) && slots_of(c)[s] == (ArgSlot::Ptr {
                    buffer: BufferId(b.0),
                    offset: flat(constant_linear(0)),
                });
        }
    } else {
        assert(launches_on_host(devices(), e)) by {
            reveal(launches_on_host);
        }
    }
}

/// Every launch runs on one of the two rows, and names no other as its peer.
proof fn lemma_launch_rows(q: nat, u: int, j: int, l: int)
    requires
        q < n_plans() && plan_event(deployment(), q, u, j) && 0 <= l < contract_of(
            deployment(),
            q,
            u,
        ).events[j].launches.len(),
    ensures
        contract_of(deployment(), q, u).events[j].launches[l].device.0 < 2 && (contract_of(
            deployment(),
            q,
            u,
        ).events[j].launches[l].peer matches Some(p) ==> p.0 < 2),
{
    lemma_plan_event(q, u, j);
    lemma_launch(call_no(q, u as nat));
}

/// The devices are two, and every launch and buffer is on one of them.
proof fn lemma_devices()
    ensures
        devices_ok(deployment()),
{
    let d = deployment();
    lemma_plans();
    reveal(devices_ok);
    assert forall|q: int, u: int, j: int, l: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
            d,
            q as nat,
            u,
        ).events.len() && 0 <= l < contract_of(d, q as nat, u).events[j].launches.len() implies {
        let launch = #[trigger] contract_of(d, q as nat, u).events[j].launches[l];
        launch.device.0 < d.devices.len() && (launch.peer matches Some(p) ==> p.0 < d.devices.len())
    } by {
        lemma_launch_rows(q as nat, u, j, l);
    }
}

/// An event of a plan is the one event of its unit.
pub proof fn lemma_plan_event(q: nat, u: int, j: int)
    requires
        q < n_plans() && plan_event(deployment(), q, u, j),
    ensures
        0 <= u < n_units(q) && j == 0 && contract_of(deployment(), q, u) == contract(
            call_no(q, u as nat),
        ),
        contract_of(deployment(), q, u).events[j] == call(call_no(q, u as nat)) && call_no(
            q,
            u as nat,
        ) < n_calls(),
{
    lemma_unit(q, u);
}

/// Two events of a plan that it leaves unordered are two calls, and neither writes a buffer that
/// the other uses.
proof fn lemma_unordered(q: nat, u: int, j: int, u2: int, j2: int)
    requires
        q < n_plans() && plan_unordered(deployment(), q, u, j, u2, j2),
    ensures
        q == 2 && u != u2 && u < 5 && u2 < 5,
        forall|b: nat|
            #![trigger uses(call_no(q, u as nat), b)]
            #![trigger uses(call_no(q, u2 as nat), b)]
            !(writes_buffer(call_no(q, u as nat), b) && uses(call_no(q, u2 as nat), b)) && !(
            writes_buffer(call_no(q, u2 as nat), b) && uses(call_no(q, u as nat), b)),
{
    lemma_plan_event(q, u, j);
    lemma_plan_event(q, u2, j2);
    let (c, c2) = (call_no(q, u as nat), call_no(q, u2 as nat));
    assert forall|b: nat|
        #![trigger uses(c, b)]
        #![trigger uses(c2, b)]
        !(writes_buffer(c, b) && uses(c2, b)) && !(writes_buffer(c2, b) && uses(c, b)) by {
        if writes_buffer(c, b) && uses(c2, b) {
            lemma_meet(c, c2, b);
        }
        if writes_buffer(c2, b) && uses(c, b) {
            lemma_meet(c2, c, b);
        }
    }
}

/// Two unordered events share no byte that one of them writes.
proof fn lemma_unordered_apart(
    q: nat,
    args: Args,
    u: int,
    j: int,
    u2: int,
    j2: int,
    m1: Mem,
    m2: Mem,
)
    requires
        args_ok(deployment(), q, args) && plan_unordered(deployment(), q, u, j, u2, j2),
    ensures
        spares_index_words_of(deployment(), q, args, u, j, u2, j2, m1, m2) && writes_disjoint_from(
            deployment(),
            q,
            args,
            u,
            j,
            u2,
            j2,
            m1,
            m2,
        ),
{
    lemma_frame_bytes(q, args);
    lemma_plan_event(q, u, j);
    lemma_plan_event(q, u2, j2);
    lemma_unordered(q, u, j, u2, j2);
    let (c, c2) = (call_no(q, u as nat), call_no(q, u2 as nat));
    lemma_event_bytes(c, m1, args);
    lemma_event_bytes(c2, m2, args);
    lemma_no_facts(c2, m2, args);
    let w = views_write_bytes(m1, args, call(c).writes);
    assert(pre_tables(m2, args, call(c2)) =~= ISet::<Addr>::empty());
    if c < 6 {
        let b = output_at(c).buf;
        assert(writes_buffer(c, b) && uses(c, b));
        lemma_uses(c, b);
        assert forall|x: Addr| #[trigger] w.contains(x) implies !views_footprint(
            m2,
            args,
            call(c2).reads,
        ).contains(x) by {
            if views_footprint(m2, args, call(c2).reads).contains(x) {
                let p = choose|p: nat|
                    p < n_reads(c2) && #[trigger] bytes_of(args, read_at(c2, p).buf).contains(x);
                let b2 = read_at(c2, p).buf;
                assert(reads_buffer(c2, b2) && uses(c2, b2));
                lemma_uses(c2, b2);
                assert(bytes_of(args, BufferId(b).0).disjoint(bytes_of(args, BufferId(b2).0)));
            }
        }
        if c2 < 6 {
            let b2 = output_at(c2).buf;
            assert(writes_buffer(c2, b2) && uses(c2, b2));
            lemma_uses(c2, b2);
            assert(bytes_of(args, BufferId(b).0).disjoint(bytes_of(args, BufferId(b2).0)));
        }
    }
}

/// **No two events of a plan conflict**, and each stays in the frame.
proof fn lemma_conflicts()
    ensures
        plan_accesses_safe(deployment()),
{
    let d = deployment();
    reveal(plan_accesses_safe);
    assert forall|q: nat, u: int, j: int, args: Args, m: Mem|
        #![trigger event_within_buffers(d, q, u, j, args, m)]
        0 <= u < d.plans[q as int].units.len() && 0 <= j < contract_of(d, q, u).events.len()
            && args_ok(d, q, args) implies event_within_buffers(d, q, u, j, args, m) by {
        lemma_frame_bytes(q, args);
        assert(plan_event(d, q, u, j));
        lemma_plan_event(q, u, j);
        let c = call_no(q, u as nat);
        lemma_event_bytes(c, m, args);
        assert forall|b: nat| #[trigger] uses(c, b) implies bytes_of(args, b).subset_of(
            frame_bytes(d, q, args),
        ) by {
            lemma_uses(c, b);
            assert(buffer_bytes(args, frame(), BufferId(b)) == bytes_of(args, BufferId(b).0));
            assert(frame().buffers.contains_key(BufferId(b)));
        }
        assert forall|x: Addr| #[trigger]
            views_footprint(m, args, call(c).reads).contains(x) implies frame_bytes(
            d,
            q,
            args,
        ).contains(x) by {
            let p = choose|p: nat|
                p < n_reads(c) && #[trigger] bytes_of(args, read_at(c, p).buf).contains(x);
            assert(reads_buffer(c, read_at(c, p).buf));
            assert(uses(c, read_at(c, p).buf));
        }
        if c < 6 {
            assert(uses(c, output_at(c).buf));
        }
    }
    assert forall|q: nat, args: Args, u: int, j: int, u2: int, j2: int, m1: Mem, m2: Mem|
        #![trigger spares_index_words_of(d, q, args, u, j, u2, j2, m1, m2)]
        args_ok(d, q, args) && plan_unordered(d, q, u, j, u2, j2) implies spares_index_words_of(
        d,
        q,
        args,
        u,
        j,
        u2,
        j2,
        m1,
        m2,
    ) by {
        lemma_unordered_apart(q, args, u, j, u2, j2, m1, m2);
    }
    assert forall|q: nat, args: Args, u: int, j: int, u2: int, j2: int, m1: Mem, m2: Mem|
        #![trigger writes_disjoint_from(d, q, args, u, j, u2, j2, m1, m2)]
        args_ok(d, q, args) && plan_unordered(d, q, u, j, u2, j2) implies writes_disjoint_from(
        d,
        q,
        args,
        u,
        j,
        u2,
        j2,
        m1,
        m2,
    ) by {
        lemma_unordered_apart(q, args, u, j, u2, j2, m1, m2);
    }
}

/// No event is a collective.
proof fn lemma_no_collective()
    ensures
        joints_plain(deployment()) && collectives_call_every_device(deployment()),
{
    let d = deployment();
    reveal(joints_plain);
    reveal(collectives_call_every_device);
    reveal(one_launch_each);
    assert forall|q: nat, u: int, j: int| #[trigger]
        plan_event(d, q, u, j) && q < d.plans.len() implies contract_of(
        d,
        q,
        u,
    ).events[j].launches.len() == 1 && event_comm(contract_of(d, q, u).events[j]) is None by {
        lemma_plan_event(q, u, j);
        lemma_launch(call_no(q, u as nat));
    }
}

/// The plans' orders point forward and are closed, and each unit's contract is there.
proof fn lemma_orders()
    ensures
        plans_have_contracts(deployment()) && plans_forward(deployment()) && plans_closed(
            deployment(),
        ),
{
    let d = deployment();
    assert forall|q: int, u: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() implies d.contracts.contains_key(
        #[trigger] d.plans[q].units[u].contract,
    ) by {
        lemma_unit(q as nat, u);
    }
    assert forall|c: ContractId| #[trigger]
        d.contracts.contains_key(c) implies d.contracts[c].events.len() == 1
        && d.contracts[c].events[0].preds.len() == 0 by {}
}

/// **The deployment is sealed.**
pub proof fn lemma_sealed()
    ensures
        seal_physical(deployment()),
{
    let d = deployment();
    lemma_orders();
    lemma_reaching();
    lemma_devices();
    assert forall|q: int, u: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() implies cites_its_events(
        #[trigger] contract_of(d, q as nat, u),
    ) && peers_copy_only(contract_of(d, q as nat, u)) by {
        lemma_unit(q as nat, u);
        lemma_cites(call_no(q as nat, u as nat));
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
        lemma_plan_event(q as nat, u, j);
        lemma_on_devices(call_no(q as nat, u as nat));
    }
    lemma_conflicts();
    lemma_no_collective();
}

/// Who names the host's buffer: the copy, which fills it, and the host's own read.
proof fn lemma_names_host(q: nat, b: BufferId, u: int, j: int)
    requires
        names_host_buffer(deployment(), q, u, j, b),
    ensures
        ({
            let (d, e, c) = (
                deployment(),
                contract_of(deployment(), q, u).events[j],
                call_no(q, u as nat),
            );
            &&& event_touches(e, b) && (c == 5 || c == 6)
            &&& driver_copy(d, e) == (c == 5) && host_run(d, e) == (c == 6) && event_writes_buffer(
                e,
                b,
            ) == (c == 5) && e.launches[0].device == row_of(c)
        }),
{
    reveal(names_host_buffer);
    reveal(event_writes_buffer);
    lemma_plan_event(q, u, j);
    let c = call_no(q, u as nat);
    lemma_touches(c, b);
    lemma_launch(c);
    lemma_uses(c, b.0);
}

/// **The one buffer of the host has one use**: the copy fills it, and the host's own code reads it.
pub proof fn lemma_host_buffer()
    ensures
        host_buffers_have_one_use(deployment()),
{
    let d = deployment();
    reveal(host_buffers_have_one_use);
    reveal(host_buffer_users);
    reveal(host_buffer_one_use);
    assert forall|q: nat, b: BufferId, u: int, j: int| #[trigger]
        names_host_buffer(d, q, u, j, b) implies {
        let (e, c) = (contract_of(d, q, u).events[j], call_no(q, u as nat));
        &&& event_touches(e, b) && (c == 5 || c == 6)
        &&& driver_copy(d, e) == (c == 5) && host_run(d, e) == (c == 6) && event_writes_buffer(e, b)
            == (c == 5) && e.launches[0].device == row_of(c)
    } by {
        lemma_names_host(q, b, u, j);
    }
}

} // verus!
