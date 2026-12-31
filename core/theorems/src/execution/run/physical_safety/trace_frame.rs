//! **The trace frame**: an integer fact that holds before trace op `t1` still holds before op `n`
//! when no op in between writes its guard bytes and each op in between misses its footprint at
//! either end. Two kinds of writer occur in the step (`int_pre_step`): some are known to miss the
//! fact's footprint at the SOURCE's memory (unordered_invocations_disjoint against the source op),
//! others at the CONSUMER's memory (unordered_invocations_disjoint against the consumer). Every
//! footprint holds the guard bytes, so no writer writes them; then both footprints are one set
//! (`lemma_footprint_guards`) and `lemma_frame` carries the fact.
#![allow(unused_imports)]
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use crate::execution::memory::*;
use coral_spec::execution::memory::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The guard bytes are in the footprint at every memory.
pub proof fn lemma_guard_bytes_in_footprint(m: Mem, args: Args, a: MemAssert)
    ensures
        guard_bytes(args, a).subset_of(footprint(m, args, a)),
{
    assert forall|x: Addr| guard_bytes(args, a).contains(x) implies footprint(m, args, a).contains(
        x,
    ) by {
        match a {
            MemAssert::Stores { view, target } => {
                let pt = choose|pt: Point| #[trigger]
                    in_box(args, pt, view.rank, view.bounds) && guards_reads(
                        args,
                        pt,
                        view.guards,
                    ).contains(x);
                assert(in_box(args, pt, view.rank, view.bounds));
            },
            MemAssert::AllHold { rank, bounds, guards, conclusion } => {
                let pt = choose|pt: Point| #[trigger]
                    in_box(args, pt, rank, bounds) && guards_reads(args, pt, guards).contains(x);
                assert(in_box(args, pt, rank, bounds));
            },
            MemAssert::Distinct { rank, bounds, guards, value } => {
                let pt = choose|pt: Point| #[trigger]
                    in_box(args, pt, rank, bounds) && guards_reads(args, pt, guards).contains(x);
                assert(in_box(args, pt, rank, bounds));
            },
            MemAssert::Apart { left, right } => {
                if exists|pt: Point| #[trigger]
                    in_box(args, pt, left.rank, left.bounds) && guards_reads(
                        args,
                        pt,
                        left.guards,
                    ).contains(x) {
                    let pt = choose|pt: Point| #[trigger]
                        in_box(args, pt, left.rank, left.bounds) && guards_reads(
                            args,
                            pt,
                            left.guards,
                        ).contains(x);
                    assert(in_box(args, pt, left.rank, left.bounds));
                } else {
                    let pt = choose|pt: Point| #[trigger]
                        in_box(args, pt, right.rank, right.bounds) && guards_reads(
                            args,
                            pt,
                            right.guards,
                        ).contains(x);
                    assert(in_box(args, pt, right.rank, right.bounds));
                }
            },
        }
    }
}

/// Agreement on a set is transitive.
pub proof fn lemma_agree_trans(m0: Mem, m1: Mem, m2: Mem, s: ISet<Addr>)
    requires
        agree_on(m0, m1, s),
        agree_on(m1, m2, s),
    ensures
        agree_on(m0, m2, s),
{
}

/// If no op in trace positions `t1 .. n` stores into `s`, memory before op `t1` and before op `n`
/// agree on `s`.
pub proof fn lemma_device_trace_agree(r: Run, t1: int, n: int, s: ISet<Addr>)
    requires
        device_trace_wf(r.trace),
        0 <= t1 <= n < r.trace.ops.len(),
        forall|w: int| t1 <= w < n ==> (#[trigger] r.trace.ops[w]).event.stores.disjoint(s),
    ensures
        agree_on(r.trace.ops[t1].event.m0, r.trace.ops[n].event.m0, s),
    decreases n - t1,
{
    if t1 < n {
        lemma_device_trace_agree(r, t1 + 1, n, s);
        let e = r.trace.ops[t1].event;
        assert(same_outside(e.m0, e.m1, e.stores));
        assert(e.m1 == r.trace.ops[t1 + 1].event.m0);
        assert(e.stores.disjoint(s));
        assert forall|x: Addr| #[trigger] s.contains(x) implies (e.m0.bytes.contains_key(x)
            <==> e.m1.bytes.contains_key(x)) && (e.m0.bytes.contains_key(x) ==> e.m0.bytes[x]
            == e.m1.bytes[x]) by {
            assert(e.stores.complement().contains(x));
        }
        assert(agree_on(e.m0, e.m1, s));
        lemma_agree_trans(e.m0, e.m1, r.trace.ops[n].event.m0, s);
    }
}

/// **The trace frame**: integer fact `a` holds before op `n` if it holds before op `t1`, no op in
/// between writes its guard bytes, and each op in between misses its footprint at the start memory
/// or at the end memory.
pub proof fn lemma_physical_safety_device_trace_frame(
    r: Run,
    args: Args,
    a: MemAssert,
    t1: int,
    n: int,
)
    requires
        device_trace_wf(r.trace),
        !(a is Stores),
        0 <= t1 <= n < r.trace.ops.len(),
        holds(no_codecs(), r.trace.ops[t1].event.m0, args, IMap::empty(), a, IMap::empty()),
        forall|w: int|
            t1 <= w < n ==> (#[trigger] r.trace.ops[w]).event.stores.disjoint(guard_bytes(args, a)),
        forall|w: int|
            t1 <= w < n ==> (#[trigger] r.trace.ops[w]).event.stores.disjoint(
                footprint(r.trace.ops[t1].event.m0, args, a),
            ) || r.trace.ops[w].event.stores.disjoint(footprint(r.trace.ops[n].event.m0, args, a)),
    ensures
        holds(no_codecs(), r.trace.ops[n].event.m0, args, IMap::empty(), a, IMap::empty()),
{
    let m0 = r.trace.ops[t1].event.m0;
    let m1 = r.trace.ops[n].event.m0;
    lemma_device_trace_agree(r, t1, n, guard_bytes(args, a));
    lemma_footprint_guards(m0, m1, args, a);
    let f = footprint(m0, args, a);
    assert forall|w: int| t1 <= w < n implies (#[trigger] r.trace.ops[w]).event.stores.disjoint(
        f,
    ) by {}
    lemma_device_trace_agree(r, t1, n, f);
    lemma_frame(no_codecs(), m0, m1, args, IMap::empty(), a, IMap::empty());
}

} // verus!
