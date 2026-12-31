//! The cut's trace (`cut_device_trace`): the ops of invocations `0..=k` in the run's order, their
//! memories replayed from these ops alone.
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use crate::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::*;
use vstd::prelude::*;
verus! {

/// The trace indices below `p` of the ops of invocations 0 to `k`, `k` included, in trace order.
#[verifier::opaque]
pub open spec fn kept_op_indices_below(r: Run, k: nat, p: nat) -> Seq<int>
    decreases p,
{
    if p == 0 {
        Seq::empty()
    } else {
        let s = kept_op_indices_below(r, k, (p - 1) as nat);
        if r.trace.ops[p - 1].step <= k {
            s.push(p - 1)
        } else {
            s
        }
    }
}

/// Memory `m0` with the events of the trace ops `idx` applied in order.
#[verifier::opaque]
pub open spec fn replay(r: Run, m0: Mem, idx: Seq<int>) -> Mem
    decreases idx.len(),
{
    if idx.len() == 0 {
        m0
    } else {
        apply(replay(r, m0, idx.drop_last()), r.trace.ops[idx.last()].event)
    }
}

// ---------------------------------------------------------------- The cut trace
/// The kept indices of the whole trace.
#[verifier::opaque]
pub open spec fn kept(r: Run, k: nat) -> Seq<int> {
    kept_op_indices_below(r, k, r.trace.ops.len())
}

/// The memory before kept op `t` of the cut: the replay of the kept ops before it.
#[verifier::opaque]
pub open spec fn cut_m0(r: Run, k: nat, t: int) -> Mem {
    replay(r, r.trace.mem0, kept(r, k).take(t))
}

/// Kept op `t` of the cut: `r`'s op, its memories replayed; loads, stores, sent and staged as in
/// `r`.
#[verifier::opaque]
pub open spec fn cut_op(r: Run, k: nat, t: int) -> DeviceOp {
    let o = r.trace.ops[kept(r, k)[t]];
    DeviceOp {
        event: EventExecution {
            m0: cut_m0(r, k, t),
            m1: apply(cut_m0(r, k, t), o.event),
            loads: o.event.loads,
            stores: o.event.stores,
        },
        ..o
    }
}

/// The cut trace: `r`'s first memory and the kept ops, in `r`'s order.
#[verifier::opaque]
pub open spec fn cut_device_trace(r: Run, k: nat) -> DeviceTrace {
    DeviceTrace { mem0: r.trace.mem0, ops: Seq::new(kept(r, k).len(), |t: int| cut_op(r, k, t)) }
}

} // verus!
