//! **A fact whose source is an op of the same invocation** ([`lemma_past_same_invocation`]). The
//! source is ordered before `n` by the plan, so it is applied in `past_mem(n)`. An op applied after
//! it, or before it and not ordered with it, misses the fact's bytes.
#![allow(
    unused_imports,
    reason = "statements and proofs only: every item here is erased by plain cargo"
)]
use super::super::int_pre_step::*;
use super::super::ownership::*;
use coral_spec::execution::run::physical_safety::ownership::*;
use super::super::holds::*;
#[cfg(verus_keep_ghost)]
use super::super::record_level::lemma_edge_hb;
use super::frame::*;
use crate::execution::run::physical_safety::past_induction::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::past_run::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// **The source op ran, before `n`**: `past_ctx` gives op `s`, the event `(u2, j2)` of `n`'s
/// invocation that the plan orders before `n`'s event. It is ordered before `n`, and it finished if
/// it states an exit fact.
proof fn lemma_past_source(d: Deployment, r: Run, n: int, u2: nat, j2: nat) -> (s: int)
    requires
        past_ctx(d, r),
        0 <= n < r.trace.ops.len(),
        plan_event(d, r.trace.ops[n].plan, u2 as int, j2 as int),
        plan_hb(
            d,
            r.trace.ops[n].plan,
            u2 as int,
            j2 as int,
            r.trace.ops[n].unit as int,
            r.trace.ops[n].local as int,
        ),
    ensures
        hb(d, run_fences(r), r.trace, s, n),
        0 <= s < n,
        r.trace.ops[s].step == r.trace.ops[n].step,
        r.trace.ops[s].plan == r.trace.ops[n].plan,
        r.trace.ops[s].unit == u2,
        r.trace.ops[s].local == j2,
        ev_of(d, r, s).int_post.len() > 0 ==> finished(r.trace.ops[s]),
{
    lemma_past_parts(d, r, n);
    assert(submission_prefix_rules(d, r) && complete_or_live(d, r) && plans_have_contracts(d)) by {
        reveal(past_ctx);
    }
    lemma_ops_name_events(d, r);
    let k = r.trace.ops[n].step as int;
    let e1 = EventRef { step: k as nat, unit: u2, local: j2 };
    assert((u2 as int) < r.invocations[k].units.len());
    assert((j2 as int) < r.invocations[k].units[u2 as int].events.len());
    let s = if invocations_complete(d, r, r.invocations.len() - 1) {
        lemma_invocations_complete(d, r, r.invocations.len() - 1);
        lemma_op_at(d, r, k, u2 as int, j2 as int)
    } else {
        reveal(complete_or_live);
        assert(plan_edge(d, r, e1, op_ref(r.trace.ops[n]))) by {
            assert(is_event(d, r, e1));
            assert(is_event(d, r, op_ref(r.trace.ops[n])));
        }
        let i = lemma_plan_edge_ran(d, r, e1, n);
        if event_of(d, r, e1).int_post.len() > 0 {
            let x = choose|x: DeviceId|
                parts(d, r, e1).contains(x) && !r.trace.ops[i].unfinished.contains(x);
            reveal(live_ok);
            reveal(walk_ctx);
            assert(unfinished_in_parts(d, r));
            lemma_post_op_finished(d, r, i, x);
        }
        i
    };
    assert(r.trace.ops[s].plan == r.invocations[k].plan);
    lemma_plan_hb_edge(d, r, s, n);
    lemma_edge_hb(d, r, s, n);
    lemma_past_order(d, r, s, n);
    s
}

/// The source op `s` of fact `f` of op `n`, as [`lemma_past_source`] finds it: its exit fact `g` is
/// the fact.
spec fn source_op(d: Deployment, r: Run, n: int, f: int, s: int, g: nat) -> bool {
    &&& has_fact(d, r, n, f)
    &&& hb(d, run_fences(r), r.trace, s, n)
    &&& r.trace.ops[s].step == r.trace.ops[n].step
    &&& g < ev_of(d, r, s).int_post.len()
    &&& ev_of(d, r, s).int_post[g as int] == n_fact(d, r, n, f)
    &&& no_writer_between(
        d,
        r.trace.ops[n].plan,
        n_args(r, n),
        r.trace.ops[n].unit as int,
        r.trace.ops[n].local as int,
        n_fact(d, r, n, f),
        IntFactSource::Post(r.trace.ops[s].unit, r.trace.ops[s].local, g),
    )
}

/// An op of `n`'s invocation that is not the source, nor before it, is neither in the plan.
proof fn lemma_not_before_source(d: Deployment, r: Run, n: int, s: int, w: int)
    requires
        past_ctx(d, r),
        0 <= n < r.trace.ops.len(),
        0 <= s < r.trace.ops.len(),
        0 <= w < r.trace.ops.len(),
        r.trace.ops[s].step == r.trace.ops[n].step,
        r.trace.ops[w].step == r.trace.ops[n].step,
        w != s,
        !hb(d, run_fences(r), r.trace, w, s),
    ensures
        !(r.trace.ops[w].unit == r.trace.ops[s].unit && r.trace.ops[w].local
            == r.trace.ops[s].local),
        !plan_hb(
            d,
            r.trace.ops[n].plan,
            r.trace.ops[w].unit as int,
            r.trace.ops[w].local as int,
            r.trace.ops[s].unit as int,
            r.trace.ops[s].local as int,
        ),
{
    assert(submission_prefix_rules(d, r)) by {
        reveal(past_ctx);
    }
    lemma_ops_name_events(d, r);
    let (on, os, ow) = (r.trace.ops[n], r.trace.ops[s], r.trace.ops[w]);
    assert(on.plan == os.plan && ow.plan == os.plan);
    if ow.unit == os.unit && ow.local == os.local {
        lemma_same_event_same_op(d, r, w, s);
    }
    if plan_hb(d, os.plan, ow.unit as int, ow.local as int, os.unit as int, os.local as int) {
        lemma_plan_hb_edge(d, r, w, s);
        lemma_edge_hb(d, r, w, s);
    }
}

/// **An op applied in `past_mem(n)` that is not the source, nor before it, stored no byte the fact
/// reads** right after the source. In `n`'s invocation the plan says so; an op of an earlier
/// invocation is not ordered with the source, so their contracts are apart.
proof fn lemma_post_writer_misses(d: Deployment, r: Run, n: int, f: int, s: int, g: nat, w: int)
    requires
        past_ctx(d, r),
        in_order_before(d, r, n),
        source_op(d, r, n, f, s, g),
        hb(d, run_fences(r), r.trace, w, n),
        w != s,
        !hb(d, run_fences(r), r.trace, w, s),
    ensures
        r.trace.ops[w].event.stores.disjoint(
            footprint(past_op(d, r, s).event.m1, n_args(r, n), n_fact(d, r, n, f)),
        ),
{
    let (m, c) = (
        past_op(d, r, s).event.m1,
        footprint(past_op(d, r, s).event.m1, n_args(r, n), n_fact(d, r, n, f)),
    );
    lemma_past_order(d, r, w, n);
    lemma_past_order(d, r, s, n);
    assert forall|x: Addr|
        !(#[trigger] r.trace.ops[w].event.stores.contains(x) && c.contains(x)) by {
        if r.trace.ops[w].event.stores.contains(x) && c.contains(x) {
            lemma_fact_byte_on_part(d, r, n, f, m, x);
            lemma_ended_stores(d, r, w, n, x);
            if r.trace.ops[w].step == r.trace.ops[n].step {
                lemma_not_before_source(d, r, n, s, w);
                lemma_own_invocation_misses(
                    d,
                    r,
                    n,
                    f,
                    IntFactSource::Post(r.trace.ops[s].unit, r.trace.ops[s].local, g),
                    w,
                    m,
                );
            } else {
                if hb(d, run_fences(r), r.trace, s, w) {
                    lemma_past_order(d, r, s, w);
                }
                lemma_past_unordered(d, r, n, w, s);
                lemma_post_consulted(d, r, s, g as int, x);
            }
        }
    }
}

/// Fact `f` of op `n`, whose source is an exit fact of an event of `n`'s invocation, holds on `n`'s
/// own past.
pub(crate) proof fn lemma_past_same_invocation(
    d: Deployment,
    r: Run,
    n: int,
    f: int,
    s: IntFactSource,
)
    requires
        past_ctx(d, r),
        in_order_before(d, r, n),
        has_fact(d, r, n, f),
        s is Post,
        int_fact_source_valid(
            d,
            r.trace.ops[n].plan,
            r.trace.ops[n].unit as int,
            r.trace.ops[n].local as int,
            n_fact(d, r, n, f),
            s,
        ),
        no_writer_between(
            d,
            r.trace.ops[n].plan,
            n_args(r, n),
            r.trace.ops[n].unit as int,
            r.trace.ops[n].local as int,
            n_fact(d, r, n, f),
            s,
        ),
    ensures
        op_entry_fact_holds(d, past_run(d, r), n, f),
{
    match s {
        IntFactSource::Post(u2, j2, g) => {
            let i = lemma_past_source(d, r, n, u2, j2);
            let (p, m) = (past_run(d, r), past_op(d, r, i).event.m1);
            lemma_past_launches(d, r, i);
            lemma_ended_whole(d, r, i, n);
            assert(p.trace.ops[i] == past_op(d, r, i));
            assert(ints_hold(ev_of(d, r, i).int_post, m, n_args(r, n)));
            assert(ev_of(d, r, i).int_post[g as int] == n_fact(d, r, n, f));
            let c = footprint(m, n_args(r, n), n_fact(d, r, n, f));
            assert forall|w: int| #[trigger]
                hb(d, run_fences(r), r.trace, w, n) && w != i && !hb(
                    d,
                    run_fences(r),
                    r.trace,
                    w,
                    i,
                ) implies r.trace.ops[w].event.stores.disjoint(c) by {
                lemma_post_writer_misses(d, r, n, f, i, g, w);
            }
            lemma_past_frame(d, r, i, n, n, c);
            lemma_past_fact_kept(d, r, n, f, m);
        },
        _ => {},
    }
}

} // verus!
