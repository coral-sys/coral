//! **The source of a carried fact ran, finished, and is ordered before op `n`**
//! (`lemma_past_source`). A byte the fact reads, at any memory, is on a device where both the
//! source's event and `n` have a part. That part of the source is logged, and facts pass on one
//! stream of a GPU (`facts_in_line`), which runs it before `n`.
#![allow(
    unused_imports,
    reason = "statements and proofs only: every item here is erased by plain cargo"
)]
use super::super::ownership::*;
use super::super::holds::*;
use crate::execution::run::physical_safety::past_induction::*;
use crate::execution::plan_verifier::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::memory::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;
use super::super::entry_carried::*;
use super::super::int_pre_step::*;
use super::super::own_args::*;
use super::frame::*;
use coral_spec::execution::run::host_static::*;
use crate::execution::run::plan_edges::*;

verus! {

/// Post source `src` of invocation `j` states fact `f` of op `n` at its end, under arguments that
/// agree on it.
pub(crate) open spec fn post_source(
    d: Deployment,
    r: Run,
    n: int,
    f: int,
    j: int,
    src: IntFactSource,
) -> bool {
    &&& has_fact(d, r, n, f) && !(n_fact(d, r, n, f) is Stores)
    &&& 0 <= j < r.trace.ops[n].step
    &&& src is Post && exit_fact_source_valid(d, r.invocations[j].plan, n_fact(d, r, n, f), src)
    &&& args_agree_for(n_fact(d, r, n, f), r.invocations[j].args, n_args(r, n))
}

/// The source's event occurrence.
pub(crate) open spec fn source_ref(j: int, src: IntFactSource) -> EventRef {
    EventRef { step: j as nat, unit: src->Post_0, local: src->Post_1 }
}

/// Invocation `j`'s shape and arguments.
proof fn lemma_past_invocation(d: Deployment, r: Run, j: int)
    requires
        past_ctx(d, r),
        0 <= j < r.invocations.len(),
    ensures
        invocation_shape_ok(d, r.invocations[j]),
        invocation_args_ok(d, r.invocations[j]),
        submission_prefix_rules(d, r),
{
    reveal(past_ctx);
    assert(invocations_ok(d, r));
}

/// The source's event has a part on the device of a byte the fact reads.
proof fn lemma_past_source_part(
    d: Deployment,
    r: Run,
    at: (int, int),
    j: int,
    src: IntFactSource,
    m: Mem,
    x: Addr,
)
    requires
        past_ctx(d, r),
        post_source(d, r, at.0, at.1, j, src),
        footprint(m, n_args(r, at.0), n_fact(d, r, at.0, at.1)).contains(x),
    ensures
        !is_host(d.devices, x.device),
        is_event(d, r, source_ref(j, src)),
        parts(d, r, source_ref(j, src)).contains(x.device),
{
    let (n, f) = at;
    lemma_past_parts(d, r, n);
    lemma_past_invocation(d, r, j);
    assert(events_touch_own_devices(d) && copy_peers_host(d)) by {
        reveal(past_ctx);
    }
    let (a, argsj, q) = (n_fact(d, r, n, f), r.invocations[j].args, r.invocations[j].plan);
    let (u, l, g) = (src->Post_0 as int, src->Post_1 as int, src->Post_2 as int);
    let ev = contract_of(d, q, u).events[l];
    lemma_fact_byte_on_part(d, r, n, f, m, x);
    lemma_footprint_args(m, argsj, n_args(r, n), a);
    lemma_fp_in_asserts(m, argsj, ev.int_post, g);
    assert(r.invocations[j].units[u].events.len() == contract_of(d, q, u).events.len());
    lemma_event_static(d, q as int, u, l);
    lemma_contract_bytes_on_devices(d, q, argsj, ev, m, x);
    assert(launched_on(ev, x.device));
}

/// The source's part and `n`'s stand on one stream of `dev`: the one states a fact, the other needs
/// one of memory.
proof fn lemma_past_source_line(
    d: Deployment,
    r: Run,
    n: int,
    e: EventRef,
    dev: DeviceId,
    at: (int, int),
)
    requires
        past_ctx(d, r),
        0 <= n < r.trace.ops.len(),
        event_of(d, r, e).int_post.len() > 0 && reads_a_fact(d, r, op_ref(r.trace.ops[n])),
        logged(r.logs, dev, at.0, e) && logged(r.logs, dev, at.1, op_ref(r.trace.ops[n])),
        !is_host(d.devices, dev),
    ensures
        entry_stream(r.logs[dev][at.0]) == entry_stream(r.logs[dev][at.1]),
        one_line(r, dev, e, op_ref(r.trace.ops[n])),
{
    assert(facts_in_line(d, r)) by {
        reveal(past_ctx);
    }
    reveal(facts_in_line);
    reveal(one_line);
}

/// Of a run whose invocations all ran, each part of an event is logged.
proof fn lemma_past_part_line(d: Deployment, r: Run, e: EventRef, dev: DeviceId) -> (n: int)
    requires
        invocations_complete(d, r, r.invocations.len() - 1),
        is_event(d, r, e),
        parts(d, r, e).contains(dev),
    ensures
        logged(r.logs, dev, n, e),
{
    let (k, u, j) = (e.step as int, e.unit as int, e.local as int);
    assert(EventRef { step: k as nat, unit: u as nat, local: j as nat } == e);
    reveal(invocations_complete);
    choose|n: int| #[trigger]
        logged(r.logs, dev, n, EventRef { step: k as nat, unit: u as nat, local: j as nat })
}

/// On a run still going: the source's part on `dev` is logged before `n`'s, on one stream, so its
/// op ran and finished.
proof fn lemma_past_source_live(
    d: Deployment,
    r: Run,
    n: int,
    e: EventRef,
    g: int,
    dev: DeviceId,
) -> (s: int)
    requires
        past_ctx(d, r),
        !invocations_complete(d, r, r.invocations.len() - 1),
        0 <= n < r.trace.ops.len(),
        e.step < r.trace.ops[n].step,
        is_event(d, r, e),
        0 <= g < event_of(d, r, e).int_post.len(),
        parts(d, r, e).contains(dev),
        parts(d, r, op_ref(r.trace.ops[n])).contains(dev),
        !is_host(d.devices, dev),
        reads_a_fact(d, r, op_ref(r.trace.ops[n])),
    ensures
        0 <= s < r.trace.ops.len(),
        op_ref(r.trace.ops[s]) == e,
        finished(r.trace.ops[s]),
        one_line(r, dev, e, op_ref(r.trace.ops[n])),
{
    lemma_past_parts(d, r, n);
    assert(walk_ctx(d, r) && live_ok(d, r) && device_trace_wf_ok(d, r) && submission_prefix_rules(
        d,
        r,
    ) && plans_have_contracts(d)) by {
        reveal(past_ctx);
        reveal(complete_or_live);
    }
    let n1 = lemma_invocations_logged_at(d, r, e, dev);
    let n2 = lemma_device_part_logged(d, r, n, dev);
    lemma_logged_invocation_order(d, r, dev, n1, n2, e, op_ref(r.trace.ops[n]));
    lemma_past_source_line(d, r, n, e, dev, (n1, n2));
    let s = lemma_stream_source_ran(d, r, dev, n1, n2, e, n);
    lemma_source_finished(d, r, s, e, dev, g);
    s
}

/// On a run whose invocations all ran, every event has a finished op.
proof fn lemma_past_source_complete(d: Deployment, r: Run, e: EventRef) -> (s: int)
    requires
        past_ctx(d, r),
        invocations_complete(d, r, r.invocations.len() - 1),
        is_event(d, r, e),
    ensures
        0 <= s < r.trace.ops.len(),
        op_ref(r.trace.ops[s]) == e,
        finished(r.trace.ops[s]),
{
    lemma_past_invocation(d, r, e.step as int);
    let s = lemma_op_at(d, r, e.step as int, e.unit as int, e.local as int);
    lemma_invocations_complete(d, r, r.invocations.len() - 1);
    assert(r.trace.ops[s].step <= r.invocations.len() - 1);
    s
}

/// **The source op of a carried fact**, given one byte `x` the fact reads at some memory.
pub(crate) proof fn lemma_past_source(
    d: Deployment,
    r: Run,
    at: (int, int),
    j: int,
    src: IntFactSource,
    m: Mem,
    x: Addr,
) -> (s: int)
    requires
        past_ctx(d, r),
        post_source(d, r, at.0, at.1, j, src),
        footprint(m, n_args(r, at.0), n_fact(d, r, at.0, at.1)).contains(x),
    ensures
        0 <= s < r.trace.ops.len(),
        op_ref(r.trace.ops[s]) == source_ref(j, src),
        r.trace.ops[s].plan == r.invocations[j].plan,
        finished(r.trace.ops[s]),
        hb(d, run_fences(r), r.trace, s, at.0),
{
    let (n, f) = at;
    let (e, dev) = (source_ref(j, src), x.device);
    lemma_past_source_part(d, r, (n, f), j, src, m, x);
    lemma_fact_byte_on_part(d, r, n, f, m, x);
    lemma_past_parts(d, r, n);
    let o = op_ref(r.trace.ops[n]);
    assert(event_of(d, r, o) == ev_of(d, r, n));
    assert(reads_a_fact(d, r, o)) by {
        reveal(reads_a_fact);
        assert(footprint(
            m,
            r.invocations[o.step as int].args,
            event_of(d, r, o).int_pre[f],
        ).contains(x));
    }
    let s = if invocations_complete(d, r, r.invocations.len() - 1) {
        assert(is_event(d, r, o)) by {
            assert(r.invocations[o.step as int].units.len()
                == d.plans[r.trace.ops[n].plan as int].units.len());
        }
        let n1 = lemma_past_part_line(d, r, e, dev);
        let n2 = lemma_past_part_line(d, r, o, dev);
        lemma_past_source_line(d, r, n, e, dev, (n1, n2));
        lemma_past_source_complete(d, r, e)
    } else {
        lemma_past_source_live(d, r, n, e, src->Post_2 as int, dev)
    };
    lemma_past_parts(d, r, s);
    assert(ref_lt(op_ref(r.trace.ops[s]), op_ref(r.trace.ops[n])));
    assert(parts_ordered(d, r)) by {
        reveal(past_ctx);
    }
    reveal(parts_ordered);
    assert(!two_lines(d, r, s, n, dev));
    assert(!side_by_side(d, r, dev, op_ref(r.trace.ops[s]), op_ref(r.trace.ops[n]))) by {
        reveal(side_by_side);
    }
    assert(parts(d, r, op_ref(r.trace.ops[s])).contains(dev) && parts(
        d,
        r,
        op_ref(r.trace.ops[n]),
    ).contains(dev));
    s
}

} // verus!
