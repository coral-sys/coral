//! **What the cases share.** The two assumptions at op `n`: an op ordered before `n` stayed in its
//! contract on the devices where `n` has a part ([`lemma_ended_whole`], [`lemma_ended_stores`]).
//! The bytes an integer fact of `n` reads are there ([`lemma_fact_byte_on_part`]). And the frame:
//! `past_mem(n)` and the memory right after an op `s` ordered before `n` agree on every set that no
//! op between them stored into ([`lemma_past_frame`], [`lemma_past_frame_start`]).
#![allow(
    unused_imports,
    reason = "statements and proofs only: every item here is erased by plain cargo"
)]
use super::super::ownership::*;
use coral_spec::execution::run::physical_safety::ownership::*;
use super::super::holds::*;
use coral_spec::execution::run::physical_safety::holds::*;
use crate::execution::run::physical_safety::past_induction::*;
use crate::execution::plan_verifier::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use crate::execution::memory::*;
use coral_spec::execution::memory::*;
use crate::execution::run::past_run::*;
use coral_spec::execution::run::past_run::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;
use super::super::int_pre_step::*;
#[cfg(verus_keep_ghost)]
use super::super::race_same_record::lemma_hb_trans;
use crate::execution::run::host_static::*;
use coral_spec::execution::run::host_static::*;

verus! {

/// Happens-before joins two ops of the trace, the earlier one first.
pub(crate) proof fn lemma_past_order(d: Deployment, r: Run, w: int, n: int)
    requires
        past_ctx(d, r),
        hb(d, run_fences(r), r.trace, w, n),
    ensures
        0 <= w < n < r.trace.ops.len(),
        !ref_lt(op_ref(r.trace.ops[n]), op_ref(r.trace.ops[w])),
        r.trace.ops[w].step <= r.trace.ops[n].step,
{
    assert(device_trace_linearizes_hb(d, r) && plans_forward(d) && fences_forward(r)
        && device_trace_ops_wf(d, r.trace)) by {
        reveal(past_ctx);
    }
    super::super::holds::lemma_hb_forward(d, r, w, n);
    lemma_hb_submission(d, r, w, n);
    let path = choose|path: Seq<int>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == w && path.last() == n && (forall|k: int|
            0 <= k < path.len() ==> 0 <= #[trigger] path[k] < r.trace.ops.len()) && (forall|k: int|
            #![trigger path[k]]
            0 <= k < path.len() - 1 ==> hb_edge(
                d,
                run_fences(r),
                r.trace.ops[path[k]],
                r.trace.ops[path[k + 1]],
            ));
    assert(0 <= path[0] < r.trace.ops.len());
    assert(0 <= path[path.len() - 1] < r.trace.ops.len());
}

/// **The two assumptions at one part that had ended before `n`**: the vendor's op or the engine's,
/// its part stayed in the contract.
pub(crate) proof fn lemma_ended_part(d: Deployment, r: Run, w: int, dev: DeviceId, n: int)
    requires
        past_ctx(d, r),
        part_before(d, r, w, dev, n),
        in_order_before(d, r, n),
    ensures
        op_event_ok(d, part_run(d, past_run(d, r), w, dev), w),
{
    if op_engine_built(d, r.trace.ops[w]) {
        assert(host_built_given(d, r)) by {
            reveal(past_ctx);
        }
        reveal(host_built_given);
    } else {
        lemma_past_assumption(d, r);
        reveal(device_safe);
    }
}

/// `past_ctx` meets every duty of the device assumption.
pub(crate) proof fn lemma_past_assumption(d: Deployment, r: Run)
    requires
        past_ctx(d, r),
    ensures
        device_safe(d, r),
        engine_duties(d, r),
{
    reveal(past_ctx);
    lemma_param_facts(d, r);
}

/// An op of the trace launches; one the engine built, or one that states an exit fact, launches
/// once.
pub(crate) proof fn lemma_past_launches(d: Deployment, r: Run, w: int)
    requires
        past_ctx(d, r),
        0 <= w < r.trace.ops.len(),
    ensures
        ev_of(d, r, w).launches.len() > 0,
        op_engine_built(d, r.trace.ops[w]) ==> ev_of(d, r, w).launches.len() == 1,
        ev_of(d, r, w).int_post.len() > 0 ==> ev_of(d, r, w).launches.len() == 1,
        ev_of(d, r, w) == event_of(d, r, op_ref(r.trace.ops[w])),
{
    lemma_past_parts(d, r, w);
    let o = r.trace.ops[w];
    assert(events_touch_own_devices(d) && joints_plain(d) && built_launch_once(d, r)) by {
        reveal(past_ctx);
    }
    let q = o.plan as int;
    assert(contract_of(d, q as nat, o.unit as int).events[o.local as int].launches.len() > 0);
    assert(op_engine_built(d, r.trace.ops[w]) ==> ev_of(d, r, w).launches.len() == 1) by {
        reveal(built_launch_once);
    }
    assert(plan_event(d, o.plan, o.unit as int, o.local as int));
    assert(ev_of(d, r, w).launches.len() > 1 ==> ev_of(d, r, w).int_post.len() == 0) by {
        reveal(joints_plain);
        reveal(joint_plain);
    }
}

/// **An op with one launch ordered before `n` kept its whole contract** on its own past.
pub(crate) proof fn lemma_ended_whole(d: Deployment, r: Run, w: int, n: int)
    requires
        past_ctx(d, r),
        in_order_before(d, r, n),
        hb(d, run_fences(r), r.trace, w, n),
        ev_of(d, r, w).launches.len() == 1,
    ensures
        op_event_ok(d, past_run(d, r), w),
        op_entry_facts_hold(d, past_run(d, r), w),
{
    lemma_past_order(d, r, w, n);
    lemma_past_launches(d, r, w);
    let e = ev_of(d, r, w);
    let dev = e.launches[0].device;
    assert(launched_on(e, dev));
    assert(part_before(d, r, w, dev, n));
    lemma_ended_part(d, r, w, dev, n);
    let p = past_run(d, r);
    assert(p.trace.ops[w] == past_op(d, r, w));
    assert(part_run(d, p, w, dev).trace.ops[w].event == p.trace.ops[w].event);
    assert(op_entry_facts_hold(d, p, w)) by {
        reveal(entry_facts_hold_below);
    }
}

/// **A byte that an op ordered before `n` stored on a device of `n` is a contract write of that
/// op**, on its own past. Of a collective only the part on that device is known to have ended, and
/// that part stored it.
pub(crate) proof fn lemma_ended_stores(d: Deployment, r: Run, w: int, n: int, x: Addr)
    requires
        past_ctx(d, r),
        in_order_before(d, r, n),
        hb(d, run_fences(r), r.trace, w, n),
        r.trace.ops[w].event.stores.contains(x),
        parts(d, r, op_ref(r.trace.ops[n])).contains(x.device),
    ensures
        contract_writes(d, past_run(d, r), w).contains(x),
        op_entry_facts_hold(d, past_run(d, r), w),
{
    let p = past_run(d, r);
    lemma_past_order(d, r, w, n);
    lemma_past_launches(d, r, w);
    assert(p.trace.ops[w] == past_op(d, r, w));
    assert(op_entry_facts_hold(d, p, w)) by {
        reveal(entry_facts_hold_below);
    }
    if ev_of(d, r, w).launches.len() > 1 {
        assert(is_joint(d, r, w));
        assert(collective_on_participants(d, r, w)) by {
            lemma_past_assumption(d, r);
            reveal(device_safe);
            assert(op_before(d, r, w, n));
        }
        assert(parts(d, r, op_ref(r.trace.ops[w])).contains(x.device)) by {
            reveal(collective_on_participants);
        }
        assert(part_before(d, r, w, x.device, n));
        lemma_ended_part(d, r, w, x.device, n);
        let q = part_run(d, p, w, x.device);
        lemma_op_partial(d, q, w);
        assert(q.trace.ops[w].event.stores.contains(x));
    } else {
        lemma_ended_whole(d, r, w, n);
        lemma_op_partial(d, p, w);
    }
}

/// **A byte an integer fact of op `n` reads, at any memory, lies on a device where `n` has a
/// part**, and not on a host.
pub(crate) proof fn lemma_fact_byte_on_part(d: Deployment, r: Run, n: int, f: int, m: Mem, x: Addr)
    requires
        past_ctx(d, r),
        has_fact(d, r, n, f),
        footprint(m, n_args(r, n), n_fact(d, r, n, f)).contains(x),
    ensures
        !is_host(d.devices, x.device),
        parts(d, r, op_ref(r.trace.ops[n])).contains(x.device),
{
    lemma_past_parts(d, r, n);
    let o = r.trace.ops[n];
    let (q, u, j, args, e) = (
        o.plan as int,
        o.unit as int,
        o.local as int,
        n_args(r, n),
        ev_of(d, r, n),
    );
    assert(events_touch_own_devices(d) && copy_peers_host(d) && no_host_word_facts(d)) by {
        reveal(past_ctx);
    }
    lemma_event_static(d, q, u, j);
    let b = lemma_fact_byte_buffer(m, args, e.int_pre[f], x);
    assert(event_states(e, b));
    assert(!is_host(d.devices, buffer_device(d.plans[q].frame, b))) by {
        assert(fact_loads(contract_of(d, q as nat, u).events[j].int_pre[f], b));
        reveal(no_host_word_facts);
    }
    assert(may_touch(e, x.device));
    assert(event_of(d, r, op_ref(o)) == e);
}

/// **An op of `n`'s own invocation that is not the fact's source, nor before it, writes nothing the
/// fact reads**, at any memory: the plan has no writer between when it is before `n` there, and two
/// events the plan leaves unordered are apart (`unordered_spare_index_words`).
pub(crate) proof fn lemma_own_invocation_misses(
    d: Deployment,
    r: Run,
    n: int,
    f: int,
    s: IntFactSource,
    w: int,
    m: Mem,
)
    requires
        past_ctx(d, r),
        has_fact(d, r, n, f),
        hb(d, run_fences(r), r.trace, w, n),
        op_entry_facts_hold(d, past_run(d, r), w),
        r.trace.ops[w].step == r.trace.ops[n].step,
        no_writer_between(
            d,
            r.trace.ops[n].plan,
            n_args(r, n),
            r.trace.ops[n].unit as int,
            r.trace.ops[n].local as int,
            n_fact(d, r, n, f),
            s,
        ),
        match s {
            IntFactSource::Entry(_) => true,
            IntFactSource::Post(u2, j2, _) => !(r.trace.ops[w].unit == u2 && r.trace.ops[w].local
                == j2) && !plan_hb(
                d,
                r.trace.ops[n].plan,
                r.trace.ops[w].unit as int,
                r.trace.ops[w].local as int,
                u2 as int,
                j2 as int,
            ),
            IntFactSource::Args => false,
        },
    ensures
        contract_writes(d, past_run(d, r), w).disjoint(
            footprint(m, n_args(r, n), n_fact(d, r, n, f)),
        ),
{
    lemma_past_order(d, r, w, n);
    lemma_past_parts(d, r, n);
    lemma_past_parts(d, r, w);
    let (o, ow, args, a) = (r.trace.ops[n], r.trace.ops[w], n_args(r, n), n_fact(d, r, n, f));
    let (q, u, j, uw, jw) = (
        o.plan,
        o.unit as int,
        o.local as int,
        ow.unit as int,
        ow.local as int,
    );
    let (pm, ew, e) = (past_mem(d, r, w), ev_of(d, r, w), ev_of(d, r, n));
    assert(past_run(d, r).trace.ops[w] == past_op(d, r, w));
    assert(ints_hold(ew.int_pre, pm, args));
    assert(submission_prefix_rules(d, r) && plan_accesses_safe(d) && device_trace_linearizes_hb(
        d,
        r,
    )) by {
        reveal(past_ctx);
    }
    if plan_hb(d, q, uw, jw, u, j) {
        assert(may_run_between(d, q, uw, jw, u, j, s));
        assert(writes_disjoint_from_fact(ew, args, a));
        assert(views_write_bytes(pm, args, ew.writes).disjoint(footprint(m, args, a)));
    } else if plan_hb(d, q, u, j, uw, jw) {
        lemma_plan_hb_edge(d, r, n, w);
    } else if uw == u && jw == j {
        lemma_same_event_same_op(d, r, w, n);
    } else {
        lemma_unordered_spare_index_words(d, q, args, uw, jw, u, j, pm, m);
        lemma_fp_in_asserts(m, args, e.int_pre, f);
        assert(footprint(m, args, a).subset_of(pre_tables(m, args, e)));
    }
}

/// Two ops before `n` that the order leaves apart: `unordered_ops_apart_before` of the past run at
/// them.
pub(crate) proof fn lemma_past_unordered(d: Deployment, r: Run, n: int, w: int, s: int)
    requires
        in_order_before(d, r, n),
        0 <= w < n && 0 <= s < n && n <= r.trace.ops.len(),
        w != s,
        !hb(d, run_fences(r), r.trace, w, s),
        !hb(d, run_fences(r), r.trace, s, w),
    ensures
        contract_writes(d, past_run(d, r), w).disjoint(contract_consults(d, past_run(d, r), s)),
{
    reveal(unordered_ops_apart_before);
    lemma_past_hb(d, r, w, s);
    lemma_past_hb(d, r, s, w);
    assert(ops_unordered(d, past_run(d, r), w, s));
}

/// The bytes exit fact `g` of op `s` reads at the end of `s`, on its own past, are among those
/// `s`'s contract consults.
pub(crate) proof fn lemma_post_consulted(d: Deployment, r: Run, s: int, g: int, x: Addr)
    requires
        0 <= s < r.trace.ops.len(),
        0 <= g < ev_of(d, r, s).int_post.len(),
        footprint(past_op(d, r, s).event.m1, n_args(r, s), ev_of(d, r, s).int_post[g]).contains(x),
    ensures
        contract_consults(d, past_run(d, r), s).contains(x),
{
    assert(past_run(d, r).trace.ops[s] == past_op(d, r, s));
    assert(asserts_footprint(
        past_op(d, r, s).event.m1,
        n_args(r, s),
        ev_of(d, r, s).int_post,
    ).contains(x));
}

// ---------------------------------------------------------------- The frame
/// One op's stores applied on two memories that agree on `c` leave them agreeing on it.
proof fn lemma_apply_both(m: Mem, m2: Mem, e: EventExecution, c: ISet<Addr>)
    requires
        agree_on(m, m2, c),
    ensures
        agree_on(apply(m, e), apply(m2, e), c),
{
}

/// An op that stores nowhere in `c` leaves it.
proof fn lemma_apply_misses(m: Mem, m2: Mem, e: EventExecution, c: ISet<Addr>)
    requires
        agree_on(m, m2, c),
        e.stores.disjoint(c),
    ensures
        agree_on(m, apply(m2, e), c),
{
}

/// The trace's first memory and `past_mem(n)` agree on a set that no op ordered before `n` stored
/// into (`k == n`).
pub(crate) proof fn lemma_past_frame_start(d: Deployment, r: Run, n: int, k: int, c: ISet<Addr>)
    requires
        forall|w: int| #[trigger]
            hb(d, run_fences(r), r.trace, w, n) ==> r.trace.ops[w].event.stores.disjoint(c),
    ensures
        agree_on(r.trace.mem0, past_mem_of_ops_below(d, r, n, k), c),
    decreases k,
{
    if k > 0 {
        lemma_past_frame_start(d, r, n, k - 1, c);
        if hb(d, run_fences(r), r.trace, k - 1, n) {
            lemma_apply_misses(
                r.trace.mem0,
                past_mem_of_ops_below(d, r, n, k - 1),
                r.trace.ops[k - 1].event,
                c,
            );
        }
    }
}

/// Up to `s`: what `s` found and what `n` found of the ops below `s` agree on a set that no op
/// before `n`, and not before `s`, stored into.
proof fn lemma_past_frame_below(d: Deployment, r: Run, s: int, n: int, k: int, c: ISet<Addr>)
    requires
        k <= s,
        hb(d, run_fences(r), r.trace, s, n),
        forall|w: int| #[trigger]
            hb(d, run_fences(r), r.trace, w, n) && w != s && !hb(d, run_fences(r), r.trace, w, s)
                ==> r.trace.ops[w].event.stores.disjoint(c),
    ensures
        agree_on(past_mem_of_ops_below(d, r, s, k), past_mem_of_ops_below(d, r, n, k), c),
    decreases k,
{
    if k > 0 {
        let (w, e) = (k - 1, r.trace.ops[k - 1].event);
        lemma_past_frame_below(d, r, s, n, w, c);
        if hb(d, run_fences(r), r.trace, w, s) {
            lemma_hb_trans(d, r, w, s, n);
            lemma_apply_both(
                past_mem_of_ops_below(d, r, s, w),
                past_mem_of_ops_below(d, r, n, w),
                e,
                c,
            );
        } else if hb(d, run_fences(r), r.trace, w, n) {
            lemma_apply_misses(
                past_mem_of_ops_below(d, r, s, w),
                past_mem_of_ops_below(d, r, n, w),
                e,
                c,
            );
        }
    }
}

/// **The frame**: the memory right after `s`, on `s`'s own past, and `past_mem(n)` agree on a set
/// that no other op ordered before `n` and not before `s` stored into (`k == n`).
pub(crate) proof fn lemma_past_frame(d: Deployment, r: Run, s: int, n: int, k: int, c: ISet<Addr>)
    requires
        past_ctx(d, r),
        s < k,
        hb(d, run_fences(r), r.trace, s, n),
        forall|w: int| #[trigger]
            hb(d, run_fences(r), r.trace, w, n) && w != s && !hb(d, run_fences(r), r.trace, w, s)
                ==> r.trace.ops[w].event.stores.disjoint(c),
    ensures
        agree_on(past_op(d, r, s).event.m1, past_mem_of_ops_below(d, r, n, k), c),
    decreases k,
{
    lemma_past_order(d, r, s, n);
    let (w, e) = (k - 1, r.trace.ops[k - 1].event);
    if w == s {
        lemma_past_frame_below(d, r, s, n, s, c);
        lemma_apply_both(
            past_mem_of_ops_below(d, r, s, s),
            past_mem_of_ops_below(d, r, n, s),
            e,
            c,
        );
    } else {
        lemma_past_frame(d, r, s, n, w, c);
        if hb(d, run_fences(r), r.trace, w, n) {
            if hb(d, run_fences(r), r.trace, w, s) {
                lemma_past_order(d, r, w, s);
            }
            lemma_apply_misses(past_op(d, r, s).event.m1, past_mem_of_ops_below(d, r, n, w), e, c);
        }
    }
}

/// A fact of op `n` that holds at `m`, whose bytes there are the same in `past_mem(n)`, holds in
/// `past_mem(n)`.
pub(crate) proof fn lemma_past_fact_kept(d: Deployment, r: Run, n: int, f: int, m: Mem)
    requires
        has_fact(d, r, n, f),
        !(n_fact(d, r, n, f) is Stores),
        holds(no_codecs(), m, n_args(r, n), IMap::empty(), n_fact(d, r, n, f), IMap::empty()),
        agree_on(m, past_mem(d, r, n), footprint(m, n_args(r, n), n_fact(d, r, n, f))),
    ensures
        op_entry_fact_holds(d, past_run(d, r), n, f),
{
    assert(past_run(d, r).trace.ops[n] == past_op(d, r, n));
    lemma_frame(
        no_codecs(),
        m,
        past_mem(d, r, n),
        n_args(r, n),
        IMap::empty(),
        n_fact(d, r, n, f),
        IMap::empty(),
    );
}

} // verus!
