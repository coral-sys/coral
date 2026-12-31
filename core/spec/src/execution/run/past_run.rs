//! **The device assumptions read op by op, each op on its own past.** `past_mem(n)` is the memory
//! the ops ordered before op `n` left, and `past_run` is the run with every op's event replayed on
//! it. In that form a device assumption can say: if no call with a false integer fact started
//! before `n`, then every part that had to finish before `n` stayed in its contract
//! (`device_safe`). It reads no memory the order does not fix, so an induction over the ops can use
//! it for the facts of op `n` before it knows them.
//!
//! The lemmas over these definitions, and a two-GPU run that meets every duty of the assumption,
//! are in coral-theorems.
//!
//! **Scope: two streams a GPU**: one for the steps, and one that carries nothing but the driver's
//! copies between this GPU and pinned memory of a host, whose views read no word of memory
//! (`at_most_two_streams`, a duty). That `i` happens before `n` (`hb`) says that the part of `i` on
//! a GPU had ended before `n` started, because `ordered_parts_have_waits`, a duty, asks a chain of
//! real waits between any two ordered parts on one GPU.
#![allow(
    unused_imports,
    reason = "statements and proofs only: every item here is erased by plain cargo"
)]
use crate::execution::plan_verifier::*;
use crate::execution::kernel_contract::*;
use crate::execution::memory::*;
use crate::execution::run::*;
use vstd::prelude::*;
verus! {

/// The stores of the ops below `k` that happen before op `n`, replayed on the trace's first memory
/// in trace order.
pub open spec fn past_mem_of_ops_below(d: Deployment, r: Run, n: int, k: int) -> Mem
    decreases k,
{
    if k <= 0 {
        r.trace.mem0
    } else if hb(d, run_fences(r), r.trace, k - 1, n) {
        apply(past_mem_of_ops_below(d, r, n, k - 1), r.trace.ops[k - 1].event)
    } else {
        past_mem_of_ops_below(d, r, n, k - 1)
    }
}

/// **The memory op `n`'s ordered predecessors left.**
pub open spec fn past_mem(d: Deployment, r: Run, n: int) -> Mem {
    past_mem_of_ops_below(d, r, n, n)
}

/// Op `i` as it stands on its own past: the same op, its event replayed on `past_mem`.
pub open spec fn past_op(d: Deployment, r: Run, i: int) -> DeviceOp {
    let o = r.trace.ops[i];
    DeviceOp {
        event: EventExecution {
            m0: past_mem(d, r, i),
            m1: apply(past_mem(d, r, i), o.event),
            loads: o.event.loads,
            stores: o.event.stores,
        },
        ..o
    }
}

/// **The run read op by op, each on its own past.** `op_entry_facts_hold`, `op_event_ok`,
/// `contracts_apart` and `entry_facts_hold_below` of it are the forms the device assumptions ask;
/// no second family of predicates is needed.
pub open spec fn past_run(d: Deployment, r: Run) -> Run {
    Run {
        trace: DeviceTrace {
            ops: Seq::new(r.trace.ops.len(), |i: int| past_op(d, r, i)),
            ..r.trace
        },
        ..r
    }
}

// ---------------------------------------------------------------- What the device assumption is
// stated with
/// The event trace op `i` runs.
pub open spec fn ev_of(d: Deployment, r: Run, i: int) -> AtomicEvent {
    contract_of(
        d,
        r.trace.ops[i].plan,
        r.trace.ops[i].unit as int,
    ).events[r.trace.ops[i].local as int]
}

/// **`collective_facts_hold`**: what the launches of every collective of every invocation need
/// holds at any memory. An entry fact that only the names of items need is left out
/// (`key_only_fact`: nothing that the event does can depend on it). It speaks of the invocations
/// and not of the trace: a collective whose other part has not started is in no trace.
#[verifier::opaque]
pub open spec fn collective_facts_hold(d: Deployment, r: Run) -> bool {
    forall|k: int, u: int, j: int, f: int, m: Mem|
        0 <= k < r.invocations.len() && #[trigger] plan_event(d, r.invocations[k].plan, u, j)
            && contract_of(d, r.invocations[k].plan, u).events[j].launches.len() > 1 && 0 <= f
            < contract_of(d, r.invocations[k].plan, u).events[j].int_pre.len() && !key_only_fact(
            d.plans[r.invocations[k].plan as int].frame,
            contract_of(d, r.invocations[k].plan, u).events[j],
            contract_of(d, r.invocations[k].plan, u).events[j].int_pre[f],
        ) ==> #[trigger] holds(
            no_codecs(),
            m,
            r.invocations[k].args,
            IMap::empty(),
            contract_of(d, r.invocations[k].plan, u).events[j].int_pre[f],
            IMap::empty(),
        )
}

/// The part of op `i` on `dev` had ended before op `n` started; `n == len`: the end of the trace,
/// every op and part. Of a collective `i` this is said only when `n` has a part on `dev` too.
pub open spec fn part_before(d: Deployment, r: Run, i: int, dev: DeviceId, n: int) -> bool {
    &&& 0 <= i < r.trace.ops.len() && 0 <= n <= r.trace.ops.len()
    &&& parts(d, r, op_ref(r.trace.ops[i])).contains(dev)
    &&& n == r.trace.ops.len() || (hb(d, run_fences(r), r.trace, i, n) && (ev_of(
        d,
        r,
        i,
    ).launches.len() > 1 ==> parts(d, r, op_ref(r.trace.ops[n])).contains(dev)))
}

/// `m` with the stores of `e` that lie in `own` applied.
pub open spec fn apply_on(m: Mem, e: EventExecution, own: ISet<Addr>) -> Mem {
    apply(m, EventExecution { stores: e.stores.intersect(own), ..e })
}

/// The part of a collective's event on `dev`: its loads and stores there, and the memory those
/// stores alone leave (`same_outside` of the part speaks of the part).
pub open spec fn part_event(e: EventExecution, dev: DeviceId) -> EventExecution {
    let own = ISet::new(|x: Addr| x.device == dev);
    let m1 = apply_on(e.m0, e, own);
    EventExecution { m0: e.m0, m1, loads: e.loads.intersect(own), stores: e.stores.intersect(own) }
}

/// The run with op `i` cut to its part on `dev` (`part_event`) when it is a collective; else the
/// run itself.
pub open spec fn part_run(d: Deployment, r: Run, i: int, dev: DeviceId) -> Run {
    let o = r.trace.ops[i];
    let e = if ev_of(d, r, i).launches.len() > 1 {
        part_event(o.event, dev)
    } else {
        o.event
    };
    Run {
        trace: DeviceTrace { ops: r.trace.ops.update(i, DeviceOp { event: e, ..o }), ..r.trace },
        ..r
    }
}

/// Op `i` is a collective that the device assumption speaks of.
pub open spec fn is_joint(d: Deployment, r: Run, i: int) -> bool {
    0 <= i < r.trace.ops.len() && !op_engine_built(d, r.trace.ops[i]) && ev_of(
        d,
        r,
        i,
    ).launches.len() > 1
}

/// Op `i` is ordered before op `n`; `n == len`: the end of the trace. Unlike `part_before` it asks
/// no device in common: `n` may wait through the host for a collective on two other GPUs.
pub open spec fn op_before(d: Deployment, r: Run, i: int, n: int) -> bool {
    0 <= i < r.trace.ops.len() && 0 <= n <= r.trace.ops.len() && (n == r.trace.ops.len() || hb(
        d,
        run_fences(r),
        r.trace,
        i,
        n,
    ))
}

/// **Every byte that op `i` loads or stores, when it is a collective, lies on a device that takes
/// part in it.** `part_run` looks at one device at a time, so without this a store on the host or
/// on a third GPU would be in no part's clause.
#[verifier::opaque]
pub open spec fn collective_on_participants(d: Deployment, r: Run, i: int) -> bool {
    is_joint(d, r, i) ==> {
        &&& forall|x: Addr| #[trigger]
            r.trace.ops[i].event.loads.contains(x) ==> parts(d, r, op_ref(r.trace.ops[i])).contains(
                x.device,
            )
        &&& forall|x: Addr| #[trigger]
            r.trace.ops[i].event.stores.contains(x) ==> parts(
                d,
                r,
                op_ref(r.trace.ops[i]),
            ).contains(x.device)
    }
}

// ---------------------------------------------------------------- Contract writes and the sources
// of host work
/// No event of any invocation writes a byte of `src`, at any memory: also one where the event's
/// entry facts are false.
#[verifier::opaque]
pub open spec fn writes_miss_any(d: Deployment, r: Run, src: ISet<Addr>) -> bool {
    let asked = |k: int, u: int, j: int, m: Mem| true;
    forall|k: int, u: int, j: int, m: Mem|
        0 <= k < r.invocations.len() && plan_event(d, r.invocations[k].plan, u, j) && asked(
            k,
            u,
            j,
            m,
        ) ==> (#[trigger] views_write_bytes(
            m,
            r.invocations[k].args,
            contract_of(d, r.invocations[k].plan, u).events[j].writes,
        )).disjoint(src)
}

} // verus!
