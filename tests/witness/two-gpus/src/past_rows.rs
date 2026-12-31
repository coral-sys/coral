//! **The run read with each op on its own past** (`past_run`: the memory that the ops ordered
//! before it left), as the trusted rows read it. No two calls race there, and every op's entry
//! facts hold there. So what those rows ask of a run is true of this one
//! (`lemma_witness_device_duties`), and none of them holds for nothing.
#[cfg(verus_keep_ghost)]
use crate::deploy::*;
use crate::full::WeightCuts;
#[cfg(verus_keep_ghost)]
use crate::launches::lemma_split_joints;
#[cfg(verus_keep_ghost)]
use crate::log_order::*;
#[cfg(verus_keep_ghost)]
use crate::run_log::lemma_dev_log;
use crate::serve_run::*;
#[cfg(verus_keep_ghost)]
use crate::serve_trace::*;
#[cfg(verus_keep_ghost)]
use crate::serve_witness::lemma_stores_slot;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, is_host, seal_physical};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::no_codecs;
use coral_spec::model::graph::OperatorGraph;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::past_run;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::{past_mem, past_op, past_mem_of_ops_below};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::{
    lemma_unordered_ops_apart_before, lemma_one_stream, lemma_param_facts, lemma_past_hb,
};
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The run, each op on its own past.
pub open spec fn wit_past(g1: OperatorGraph, p: WeightCuts) -> Run {
    past_run(wit_d(g1, p), wit_run())
}

/// Op `i` there is op `i` of the run, at its record's arguments, from another memory.
proof fn lemma_past_fields(g1: OperatorGraph, p: WeightCuts, i: nat)
    requires
        i < 64,
    ensures
        ({
            let (d, q) = (wit_d(g1, p), wit_past(g1, p));
            let o = q.trace.ops[i as int];
            &&& q.trace.ops.len() == 64 && o.event.m0 == past_mem(d, wit_run(), i as int)
            &&& contract_of(d, o.plan, o.unit as int).events[o.local as int] == op_event(i)
            &&& q.invocations[o.step as int].args == run_args(op_record(i))
        }),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    lemma_op_pos(i);
    lemma_op_event(g1, p, i);
    assert(past_run(d, r).trace.ops[i as int] == past_op(d, r, i as int));
    assert(r.invocations[op_record(i) as int] == wit_invocation(op_record(i)));
}

/// **No data race** (`contracts_apart`), each call read on its own past: an event's bytes lie in
/// the slots of its buffers at any memory.
proof fn lemma_past_race_free(g1: OperatorGraph, p: WeightCuts)
    ensures
        contracts_apart(wit_d(g1, p), wit_past(g1, p)),
{
    reveal(contracts_apart);
    let (d, r, q) = (wit_d(g1, p), wit_run(), wit_past(g1, p));
    lemma_past_fields(g1, p, 0);
    assert forall|i: int, i2: int|
        0 <= i < q.trace.ops.len() && 0 <= i2 < q.trace.ops.len() && #[trigger] ops_unordered(
            d,
            q,
            i,
            i2,
        ) implies contract_writes(d, q, i).disjoint(contract_consults(d, q, i2)) by {
        lemma_past_hb(d, r, i, i2);
        lemma_past_hb(d, r, i2, i);
        lemma_past_fields(g1, p, i as nat);
        lemma_past_fields(g1, p, i2 as nat);
        let (e, e2) = (q.trace.ops[i].event, q.trace.ops[i2].event);
        assert forall|a: Addr| #[trigger]
            contract_writes(d, q, i).contains(a) implies !contract_consults(d, q, i2).contains(
            a,
        ) by {
            if contract_consults(d, q, i2).contains(a) {
                let b = lemma_writes_slot(g1, p, i as nat, e.m0, a);
                let at_end = asserts_footprint(
                    e2.m1,
                    run_args(op_record(i2 as nat)),
                    op_event(i2 as nat).int_post,
                ).contains(a);
                let b2 = lemma_touches_slot(
                    g1,
                    p,
                    i2 as nat,
                    if at_end {
                        e2.m1
                    } else {
                        e2.m0
                    },
                    a,
                );
                lemma_slot_hb(g1, p, i as nat, i2 as nat, b, b2);
            }
        }
    }
}

/// The bytes that op `n`'s entry facts read in the run.
spec fn fact_bytes(n: nat) -> ISet<Addr> {
    asserts_footprint(wit_mem(n), run_args(op_record(n)), op_event(n).int_pre)
}

/// Up to op `k`, op `n`'s past agrees with the run's memory on them: every op that stores such a
/// byte is ordered before `n`.
proof fn lemma_past_agrees_on_facts(g1: OperatorGraph, p: WeightCuts, n: nat, k: nat)
    requires
        k <= n < 64,
    ensures
        agree_on(
            past_mem_of_ops_below(wit_d(g1, p), wit_run(), n as int, k as int),
            wit_mem(k),
            fact_bytes(n),
        ),
    decreases k,
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    if k > 0 {
        let w = (k - 1) as nat;
        lemma_past_agrees_on_facts(g1, p, n, w);
        lemma_witness_mem_step(w);
        assert(r.trace.ops[w as int] == wit_op(w));
        assert forall|x: Addr| #[trigger] fact_bytes(n).contains(x) implies hb(
            d,
            run_fences(r),
            r.trace,
            w as int,
            n as int,
        ) || !wit_stores(w).contains(x) by {
            if wit_stores(w).contains(x) {
                let b = lemma_stores_slot(w, x);
                let b2 = lemma_touches_slot(g1, p, n, wit_mem(n), x);
                lemma_slot_hb(g1, p, w, n, b, b2);
            }
        }
        assert forall|x: Addr| !wit_stores(w).contains(x) implies #[trigger] wit_stores(
            w,
        ).complement().contains(x) by {}
    }
}

/// **Every op's entry facts hold on its own past**, as they do in the run.
proof fn lemma_past_facts_hold(g1: OperatorGraph, p: WeightCuts)
    requires
        forall|i: int| 0 <= i < 64 ==> #[trigger] op_entry_facts_hold(wit_d(g1, p), wit_run(), i),
    ensures
        entry_facts_hold_below(wit_d(g1, p), wit_past(g1, p), 64),
{
    reveal(entry_facts_hold_below);
    let (d, r, q) = (wit_d(g1, p), wit_run(), wit_past(g1, p));
    lemma_wit_run();
    assert forall|i: int| 0 <= i < 64 implies #[trigger] op_entry_facts_hold(d, q, i) by {
        let n = i as nat;
        lemma_past_fields(g1, p, n);
        lemma_op_event(g1, p, n);
        lemma_op_pos(n);
        lemma_past_agrees_on_facts(g1, p, n, n);
        let (s, m0, m, args) = (
            op_event(n).int_pre,
            wit_mem(n),
            past_mem(d, r, i),
            run_args(op_record(n)),
        );
        assert(op_entry_facts_hold(d, r, i) && r.invocations[op_record(n) as int] == wit_invocation(
            op_record(n),
        ));
        assert(ints_hold(s, m0, args));
        assert forall|k: int| 0 <= k < s.len() implies !(s[k] is Stores) && holds(
            no_codecs(),
            m,
            args,
            IMap::empty(),
            #[trigger] s[k],
            IMap::empty(),
        ) by {
            assert forall|x: Addr| #[trigger]
                footprint(m0, args, s[k]).contains(x) implies fact_bytes(n).contains(x) by {}
            lemma_frame(no_codecs(), m0, m, args, IMap::empty(), s[k], IMap::empty());
        }
    }
}

/// **What every trusted row about bytes asks of a run, this run meets** (`engine_duties`), and no
/// call of it had a false fact.
pub proof fn lemma_witness_device_duties(g1: OperatorGraph, p: WeightCuts)
    requires
        submission_prefix_rules(wit_d(g1, p), wit_run()),
        invocations_args_ok(wit_d(g1, p), wit_run()),
        seal_physical(wit_d(g1, p)),
        forall|i: int| 0 <= i < 64 ==> #[trigger] op_entry_facts_hold(wit_d(g1, p), wit_run(), i),
    ensures
        engine_duties(wit_d(g1, p), wit_run()),
        entry_facts_hold_below(wit_d(g1, p), wit_past(g1, p), wit_run().trace.ops.len() as int)
            && unordered_ops_apart_before(
            wit_d(g1, p),
            wit_past(g1, p),
            wit_run().trace.ops.len() as int,
        ),
{
    lemma_wit_run();
    // Every entry of the example's logs is on one stream.
    assert forall|dev: DeviceId, n: int|
        wit_run().logs.contains_key(dev) && !is_host(wit_d(g1, p).devices, dev) && 0 <= n
            < wit_run().logs[dev].len() && !(wit_run().logs[dev][n] is Saw) implies entry_stream(
        #[trigger] wit_run().logs[dev][n],
    ) == Some(0nat) by {
        lemma_dev_log(dev, 0);
        lemma_dev_log(dev, n as nat);
    }
    lemma_one_stream(wit_d(g1, p), wit_run(), 0);
    lemma_split_joints(g1, p, run_shape(), wit_codec());
    lemma_param_facts(wit_d(g1, p), wit_run());
    lemma_past_race_free(g1, p);
    lemma_unordered_ops_apart_before(wit_d(g1, p), wit_past(g1, p));
    lemma_past_facts_hold(g1, p);
}

} // verus!
