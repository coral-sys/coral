//! `order_meet` leaves out no pair that shares a host byte (`lemma_order_meet_covers`): when an
//! early part's event may write a host byte that a trace op consults, `order_meet` holds of every
//! two of their parts. So `early_parts_apart`, which asks for a wait only where `order_meet` holds,
//! lets no race on a host byte through by its choice of pairs.
#![allow(
    unused_imports,
    reason = "statements and proofs only: every item here is erased by plain cargo"
)]
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
use coral_spec::execution::run::host_static::*;
use vstd::prelude::*;

verus! {

/// A host byte that event `e`'s contract names at memory `m` is one of the host bytes it accesses;
/// one that its write views may store is one of the host bytes it may write.
proof fn lemma_host_byte_accessed(d: Deployment, r: Run, e: EventRef, m: Mem, z: Addr)
    requires
        host_bytes_in_buffers(d),
        is_event(d, r, e),
        args_ok(d, r.invocations[e.step as int].plan, r.invocations[e.step as int].args),
        is_host(d.devices, z.device),
        ({
            let (c, args) = (event_of(d, r, e), r.invocations[e.step as int].args);
            views_footprint(m, args, c.reads).contains(z) || views_write_bytes(
                m,
                args,
                c.writes,
            ).contains(z) || views_index_words(args, c.writes).contains(z) || asserts_footprint(
                m,
                args,
                c.int_pre,
            ).contains(z) || asserts_footprint(m, args, c.int_post).contains(z)
        }),
    ensures
        host_access_bytes(d, r, e).contains(z),
        views_write_bytes(m, r.invocations[e.step as int].args, event_of(d, r, e).writes).contains(
            z,
        ) ==> host_write_bytes(d, r, e).contains(z),
{
    let (q, args, c) = (
        r.invocations[e.step as int].plan,
        r.invocations[e.step as int].args,
        event_of(d, r, e),
    );
    let f = d.plans[q as int].frame;
    assert(plan_event(d, q, e.unit as int, e.local as int));
    assert(host_byte_in_buffer(
        d,
        q,
        args,
        contract_of(d, q, e.unit as int).events[e.local as int],
        m,
        z,
    )) by {
        reveal(host_bytes_in_buffers);
    }
    reveal(host_byte_in_buffer);
    let b = choose|b: BufferId|
        f.buffers.contains_key(b) && is_host(d.devices, buffer_device(f, b)) && event_accesses(c, b)
            && #[trigger] buffer_bytes(args, f, b).contains(z) && (views_write_bytes(
            m,
            args,
            c.writes,
        ).contains(z) ==> event_writes_buffer(c, b));
    assert(event_accesses(c, b) && buffer_bytes(args, f, b).contains(z));
    reveal(host_access_bytes);
    reveal(host_write_bytes);
}

/// **No pair that shares a host byte is left out of `order_meet`**: event `e` may write host byte
/// `z` (`event_write_bytes`) and trace op `i`, whose loads and stores stay in its contract,
/// consults it (`op_consults`: its loads and stores, its read views, its write views' index words,
/// its facts before and after). Then `order_meet` holds of the op's part on `at.0` and `e`'s part
/// on `at.1`, whichever those are.
pub proof fn lemma_order_meet_covers(
    d: Deployment,
    r: Run,
    e: EventRef,
    i: int,
    at: (DeviceId, DeviceId),
    z: Addr,
)
    requires
        host_bytes_in_buffers(d),
        is_event(d, r, e),
        args_ok(d, r.invocations[e.step as int].plan, r.invocations[e.step as int].args),
        0 <= i < r.trace.ops.len(),
        is_event(d, r, op_ref(r.trace.ops[i])),
        r.trace.ops[i].plan == r.invocations[r.trace.ops[i].step as int].plan,
        args_ok(d, r.trace.ops[i].plan, r.invocations[r.trace.ops[i].step as int].args),
        r.trace.ops[i].event.loads.subset_of(
            views_footprint(
                r.trace.ops[i].event.m0,
                r.invocations[r.trace.ops[i].step as int].args,
                event_of(d, r, op_ref(r.trace.ops[i])).reads,
            ),
        ),
        r.trace.ops[i].event.stores.subset_of(
            views_write_bytes(
                r.trace.ops[i].event.m0,
                r.invocations[r.trace.ops[i].step as int].args,
                event_of(d, r, op_ref(r.trace.ops[i])).writes,
            ),
        ),
        is_host(d.devices, z.device),
        event_write_bytes(d, r, e).contains(z),
        op_consults(d, r, i).contains(z),
    ensures
        order_meet(d, r, (op_ref(r.trace.ops[i]), at.0), (e, at.1)),
{
    let o = r.trace.ops[i];
    let (k, c) = (e.step as int, event_of(d, r, e));
    let m = r.invocations[k].units[e.unit as int].events[e.local as int].m0;
    assert(views_write_bytes(m, r.invocations[k].args, c.writes).contains(z)) by {
        reveal(event_write_bytes);
        let w = choose|w: int|
            0 <= w < c.writes.len() && #[trigger] view_write_bytes(
                m,
                r.invocations[k].args,
                c.writes[w],
            ).contains(z);
        assert(view_write_bytes(m, r.invocations[k].args, c.writes[w]).contains(z));
    }
    lemma_host_byte_accessed(d, r, e, m, z);
    let ae = event_of(d, r, op_ref(o));
    if asserts_footprint(o.event.m1, r.invocations[o.step as int].args, ae.int_post).contains(z) {
        lemma_host_byte_accessed(d, r, op_ref(o), o.event.m1, z);
    } else {
        lemma_host_byte_accessed(d, r, op_ref(o), o.event.m0, z);
    }
    reveal(order_meet);
    assert(!host_write_bytes(d, r, e).disjoint(host_access_bytes(d, r, op_ref(o))));
}

} // verus!
