//! **An entry fact of a later invocation** ([`lemma_past_carried`]), carried from the exit of the
//! invocation before. Its source, back along the invocations that pass it on, is an op `s` of an
//! earlier invocation or the first invocation's start. A byte the fact reads puts `s` and `n` on
//! one GPU, and on one stream of it (`facts_in_line`), which orders `s` before `n`. An op applied
//! in `past_mem(n)` may be a collective of which only the part on `n`'s device has ended; the fact
//! reads no byte of another device, so that part is enough.
#![allow(
    unused_imports,
    reason = "statements and proofs only: every item here is erased by plain cargo"
)]
use super::super::ownership::*;
use coral_spec::execution::run::physical_safety::ownership::*;
use super::super::holds::*;
use coral_spec::execution::run::physical_safety::holds::*;
use crate::execution::run::physical_safety::past_induction::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use crate::execution::memory::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::past_run::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;
use super::super::super::carry_proof::*;
use super::super::entry_carried::*;
use super::super::int_pre_step::*;
use super::super::own_args::*;
use super::carried_source::*;
use super::frame::*;
use coral_spec::execution::run::host_static::*;

verus! {

/// An op of an invocation that writes nothing fact `a` reads but at its source `src` or before it
/// misses the fact, at any memory.
proof fn lemma_invocation_misses(
    d: Deployment,
    r: Run,
    w: int,
    a: MemAssert,
    args: Args,
    src: IntFactSource,
    m: Mem,
)
    requires
        past_ctx(d, r),
        0 <= w < r.trace.ops.len(),
        op_entry_facts_hold(d, past_run(d, r), w),
        !(a is Stores),
        args_agree_for(a, r.invocations[r.trace.ops[w].step as int].args, args),
        no_writer_after(
            d,
            r.trace.ops[w].plan,
            r.invocations[r.trace.ops[w].step as int].args,
            a,
            src,
        ),
        match src {
            IntFactSource::Entry(_) => true,
            IntFactSource::Post(u2, j2, _) => !(r.trace.ops[w].unit == u2 && r.trace.ops[w].local
                == j2) && !plan_hb(
                d,
                r.trace.ops[w].plan,
                r.trace.ops[w].unit as int,
                r.trace.ops[w].local as int,
                u2 as int,
                j2 as int,
            ),
            IntFactSource::Args => false,
        },
    ensures
        contract_writes(d, past_run(d, r), w).disjoint(footprint(m, args, a)),
{
    lemma_past_parts(d, r, w);
    let (o, pm, ew) = (r.trace.ops[w], past_mem(d, r, w), ev_of(d, r, w));
    let argsw = r.invocations[o.step as int].args;
    assert(past_run(d, r).trace.ops[w] == past_op(d, r, w));
    assert(plan_event(d, o.plan, o.unit as int, o.local as int));
    assert(writes_disjoint_from_fact(ew, argsw, a));
    assert(ints_hold(ew.int_pre, pm, argsw));
    assert(views_write_bytes(pm, argsw, ew.writes).disjoint(footprint(m, argsw, a)));
    lemma_footprint_args(m, argsw, args, a);
}

/// An op ordered before `n`, of `n`'s invocation or of one that passes the fact on, stored nothing
/// the fact reads at `m`.
proof fn lemma_passed_on(d: Deployment, r: Run, at: (int, int), xn: nat, j: int, w: int, m: Mem)
    requires
        past_ctx(d, r),
        in_order_before(d, r, at.0),
        entry_fact(d, r, at.0, at.1, xn),
        chain_from(
            d,
            r,
            j,
            r.trace.ops[at.0].step as int,
            n_fact(d, r, at.0, at.1),
            n_args(r, at.0),
        ),
        hb(d, run_fences(r), r.trace, w, at.0),
        j < r.trace.ops[w].step,
    ensures
        r.trace.ops[w].event.stores.disjoint(
            footprint(m, n_args(r, at.0), n_fact(d, r, at.0, at.1)),
        ),
{
    let (n, f) = at;
    reveal(entry_fact);
    lemma_past_order(d, r, w, n);
    lemma_past_parts(d, r, w);
    let (a, args, k) = (n_fact(d, r, n, f), n_args(r, n), r.trace.ops[w].step as int);
    assert forall|x: Addr| r.trace.ops[w].event.stores.contains(x) implies !footprint(
        m,
        args,
        a,
    ).contains(x) by {
        if footprint(m, args, a).contains(x) {
            lemma_fact_byte_on_part(d, r, n, f, m, x);
            lemma_ended_stores(d, r, w, n, x);
            if k == r.trace.ops[n].step {
                lemma_own_invocation_misses(d, r, n, f, IntFactSource::Entry(xn), w, m);
            } else {
                assert(passes(d, r, k, a, args)) by {
                    reveal(chain_from);
                }
                lemma_invocation_misses(d, r, w, a, args, IntFactSource::Entry(0), m);
            }
        }
    }
}

/// Another op ordered before `n` and not before the source `s`, of the source's invocation or an
/// earlier one, stored nothing the fact reads right after `s`.
proof fn lemma_beside_source(d: Deployment, r: Run, n: int, f: int, s: int, g: int, w: int)
    requires
        past_ctx(d, r),
        in_order_before(d, r, n),
        has_fact(d, r, n, f),
        !(n_fact(d, r, n, f) is Stores),
        hb(d, run_fences(r), r.trace, s, n),
        hb(d, run_fences(r), r.trace, w, n),
        w != s,
        !hb(d, run_fences(r), r.trace, w, s),
        r.trace.ops[w].step <= r.trace.ops[s].step,
        0 <= g < ev_of(d, r, s).int_post.len(),
        ev_of(d, r, s).int_post[g] == n_fact(d, r, n, f),
        args_agree_for(
            n_fact(d, r, n, f),
            r.invocations[r.trace.ops[s].step as int].args,
            n_args(r, n),
        ),
        no_writer_after(
            d,
            r.trace.ops[s].plan,
            r.invocations[r.trace.ops[s].step as int].args,
            n_fact(d, r, n, f),
            IntFactSource::Post(r.trace.ops[s].unit, r.trace.ops[s].local, g as nat),
        ),
    ensures
        r.trace.ops[w].event.stores.disjoint(
            footprint(past_op(d, r, s).event.m1, n_args(r, n), n_fact(d, r, n, f)),
        ),
{
    lemma_past_order(d, r, w, n);
    lemma_past_order(d, r, s, n);
    lemma_past_parts(d, r, w);
    lemma_past_parts(d, r, s);
    let (os, ow, a, args, m) = (
        r.trace.ops[s],
        r.trace.ops[w],
        n_fact(d, r, n, f),
        n_args(r, n),
        past_op(d, r, s).event.m1,
    );
    assert(submission_prefix_rules(d, r)) by {
        reveal(past_ctx);
    }
    assert forall|x: Addr| ow.event.stores.contains(x) implies !footprint(m, args, a).contains(
        x,
    ) by {
        if footprint(m, args, a).contains(x) {
            lemma_fact_byte_on_part(d, r, n, f, m, x);
            lemma_ended_stores(d, r, w, n, x);
            if ow.step == os.step {
                let src = IntFactSource::Post(os.unit, os.local, g as nat);
                if ow.unit == os.unit && ow.local == os.local {
                    lemma_same_event_same_op(d, r, w, s);
                } else if plan_hb(
                    d,
                    ow.plan,
                    ow.unit as int,
                    ow.local as int,
                    os.unit as int,
                    os.local as int,
                ) {
                    lemma_plan_hb_edge(d, r, w, s);
                    super::super::record_level::lemma_edge_hb(d, r, w, s);
                } else {
                    lemma_invocation_misses(d, r, w, a, args, src, m);
                }
            } else {
                if hb(d, run_fences(r), r.trace, s, w) {
                    lemma_past_order(d, r, s, w);
                }
                lemma_past_unordered(d, r, n, w, s);
                lemma_footprint_args(m, n_args(r, s), args, a);
                lemma_post_consulted(d, r, s, g, x);
            }
        }
    }
}

/// The fact holds right after its source, on the source's own past, under `n`'s arguments.
proof fn lemma_at_source(d: Deployment, r: Run, n: int, f: int, s: int, g: int)
    requires
        past_ctx(d, r),
        in_order_before(d, r, n),
        !(n_fact(d, r, n, f) is Stores),
        hb(d, run_fences(r), r.trace, s, n),
        finished(r.trace.ops[s]),
        0 <= g < ev_of(d, r, s).int_post.len(),
        ev_of(d, r, s).int_post[g] == n_fact(d, r, n, f),
        args_agree_for(
            n_fact(d, r, n, f),
            r.invocations[r.trace.ops[s].step as int].args,
            n_args(r, n),
        ),
    ensures
        holds(
            no_codecs(),
            past_op(d, r, s).event.m1,
            n_args(r, n),
            IMap::empty(),
            n_fact(d, r, n, f),
            IMap::empty(),
        ),
{
    lemma_past_order(d, r, s, n);
    lemma_past_launches(d, r, s);
    lemma_ended_whole(d, r, s, n);
    let (p, a, args, m) = (
        past_run(d, r),
        n_fact(d, r, n, f),
        r.invocations[r.trace.ops[s].step as int].args,
        past_op(d, r, s).event.m1,
    );
    assert(p.trace.ops[s] == past_op(d, r, s));
    lemma_op_event_full(d, p, s);
    assert(ints_hold(ev_of(d, r, s).int_post, m, args));
    assert(holds(no_codecs(), m, args, IMap::empty(), ev_of(d, r, s).int_post[g], IMap::empty()));
    lemma_int_args(
        no_codecs(),
        m,
        args,
        IMap::empty(),
        n_args(r, n),
        IMap::empty(),
        a,
        IMap::empty(),
    );
}

/// A fact that reads no byte in `past_mem(n)` holds there: its terms evaluate at a full memory and
/// it names a word, so no point of its box is live.
proof fn lemma_past_no_byte(d: Deployment, r: Run, n: int, f: int, xn: nat)
    requires
        past_ctx(d, r),
        entry_fact(d, r, n, f, xn),
        forall|x: Addr| !footprint(past_mem(d, r, n), n_args(r, n), n_fact(d, r, n, f)).contains(x),
    ensures
        op_entry_fact_holds(d, past_run(d, r), n, f),
{
    reveal(entry_fact);
    lemma_past_parts(d, r, n);
    let (a, args, pm, q) = (
        n_fact(d, r, n, f),
        n_args(r, n),
        past_mem(d, r, n),
        r.trace.ops[n].plan as int,
    );
    assert(footprint(pm, args, a) =~= ISet::<Addr>::empty());
    super::super::trace_frame::lemma_guard_bytes_in_footprint(pm, args, a);
    assert(guard_bytes(args, a) =~= ISet::<Addr>::empty());
    let mf = Mem { bytes: IMap::new(|x: Addr| true, |x: Addr| 0u8) };
    assert(full_mem(mf)) by {
        reveal(full_mem);
    }
    assert(int_facts_defined(d) && entry_facts_read_words(d)) by {
        reveal(past_ctx);
    }
    assert(d.plans[q].entry[xn as int] == a);
    assert(int_fact_defined(mf, args, d.plans[q].entry[xn as int])) by {
        reveal(int_facts_defined);
    }
    reveal(entry_facts_read_words);
    let b = choose|b: BufferId| #[trigger] fact_loads(d.plans[q].entry[xn as int], b);
    lemma_no_byte_holds(pm, mf, args, a, b);
    assert(past_run(d, r).trace.ops[n] == past_op(d, r, n));
}

/// **The walk's end at an op**: the fact is an exit fact of an event of invocation `j`, and every
/// invocation between passes it on.
proof fn lemma_past_from_post(
    d: Deployment,
    r: Run,
    n: int,
    f: int,
    xn: nat,
    j: int,
    src: IntFactSource,
)
    requires
        past_ctx(d, r),
        in_order_before(d, r, n),
        entry_fact(d, r, n, f, xn),
        post_source(d, r, n, f, j, src),
        no_writer_after(d, r.invocations[j].plan, r.invocations[j].args, n_fact(d, r, n, f), src),
        chain_from(d, r, j, r.trace.ops[n].step as int, n_fact(d, r, n, f), n_args(r, n)),
    ensures
        op_entry_fact_holds(d, past_run(d, r), n, f),
{
    let (a, args) = (n_fact(d, r, n, f), n_args(r, n));
    let at_n = footprint(past_mem(d, r, n), args, a);
    if exists|x: Addr| at_n.contains(x) {
        let x = choose|x: Addr| at_n.contains(x);
        let s = lemma_past_source(d, r, (n, f), j, src, past_mem(d, r, n), x);
        let (g, m) = (src->Post_2 as int, past_op(d, r, s).event.m1);
        assert(ev_of(d, r, s).int_post[g] == a);
        assert(src == IntFactSource::Post(r.trace.ops[s].unit, r.trace.ops[s].local, g as nat));
        lemma_at_source(d, r, n, f, s, g);
        let c = footprint(m, args, a);
        assert forall|w: int| #[trigger]
            hb(d, run_fences(r), r.trace, w, n) && w != s && !hb(
                d,
                run_fences(r),
                r.trace,
                w,
                s,
            ) implies r.trace.ops[w].event.stores.disjoint(c) by {
            if r.trace.ops[w].step > j {
                lemma_passed_on(d, r, (n, f), xn, j, w, m);
            } else {
                lemma_beside_source(d, r, n, f, s, g, w);
            }
        }
        lemma_past_order(d, r, s, n);
        lemma_past_frame(d, r, s, n, n, c);
        lemma_past_fact_kept(d, r, n, f, m);
    } else {
        lemma_past_no_byte(d, r, n, f, xn);
    }
}

/// **The walk's end at the start**: the fact is entry fact `x` of the first invocation, and every
/// invocation before `n`'s passes it on.
pub(crate) proof fn lemma_past_from_start(d: Deployment, r: Run, n: int, f: int, xn: nat, x: int)
    requires
        past_ctx(d, r),
        in_order_before(d, r, n),
        entry_fact(d, r, n, f, xn),
        0 <= x < entry_of(d, r, 0).len(),
        entry_of(d, r, 0)[x] == n_fact(d, r, n, f),
        args_agree_for(n_fact(d, r, n, f), r.invocations[0].args, n_args(r, n)),
        chain_from(d, r, -1, r.trace.ops[n].step as int, n_fact(d, r, n, f), n_args(r, n)),
    ensures
        op_entry_fact_holds(d, past_run(d, r), n, f),
{
    assert(has_fact(d, r, n, f) && !(n_fact(d, r, n, f) is Stores)) by {
        reveal(entry_fact);
    }
    lemma_past_parts(d, r, n);
    let (a, args, m) = (n_fact(d, r, n, f), n_args(r, n), r.trace.mem0);
    assert(startup_ints_ok(d, r) && m == invocation_entry(r.invocations[0])) by {
        reveal(past_ctx);
    }
    assert(!(entry_of(d, r, 0)[x] is Stores));
    lemma_int_args(
        no_codecs(),
        m,
        r.invocations[0].args,
        IMap::empty(),
        args,
        IMap::empty(),
        a,
        IMap::empty(),
    );
    let c = footprint(m, args, a);
    assert forall|w: int| #[trigger]
        hb(d, run_fences(r), r.trace, w, n) implies r.trace.ops[w].event.stores.disjoint(c) by {
        lemma_passed_on(d, r, (n, f), xn, -1, w, m);
    }
    lemma_past_frame_start(d, r, n, n, c);
    lemma_past_fact_kept(d, r, n, f, m);
}

/// **The walk**: the fact is entry fact `x` of invocation `j`, and every invocation from `j` on
/// that is before `n`'s passes it on. One invocation back it is an exit fact, whose source is an op
/// of that invocation or that invocation's entry.
proof fn lemma_past_walk(d: Deployment, r: Run, n: int, f: int, xn: nat, j: int, x: int)
    requires
        past_ctx(d, r),
        in_order_before(d, r, n),
        entry_fact(d, r, n, f, xn),
        0 <= j <= r.trace.ops[n].step,
        0 <= x < entry_of(d, r, j).len(),
        entry_of(d, r, j)[x] == n_fact(d, r, n, f),
        args_agree_for(n_fact(d, r, n, f), r.invocations[j].args, n_args(r, n)),
        chain_from(d, r, j - 1, r.trace.ops[n].step as int, n_fact(d, r, n, f), n_args(r, n)),
    ensures
        op_entry_fact_holds(d, past_run(d, r), n, f),
    decreases j,
{
    if j == 0 {
        lemma_past_from_start(d, r, n, f, xn, x);
    } else {
        assert(has_fact(d, r, n, f) && !(n_fact(d, r, n, f) is Stores)) by {
            reveal(entry_fact);
        }
        lemma_past_parts(d, r, n);
        let (k, a, args) = (r.trace.ops[n].step as int, n_fact(d, r, n, f), n_args(r, n));
        let (q, argsp) = (r.invocations[j - 1].plan, r.invocations[j - 1].args);
        assert(int_carry_next(d, r) && invocation_args_ok(d, r.invocations[j - 1])) by {
            reveal(past_ctx);
        }
        assert(!(entry_of(d, r, j)[x] is Stores));
        reveal(int_carry_next);
        let y = choose|y: int|
            0 <= y < exit_of(d, r, j - 1).len() && #[trigger] carried(d, r, j - 1, y, j, x);
        assert(exit_of(d, r, j - 1)[y] == a && args_agree_for(a, argsp, r.invocations[j].args));
        lemma_args_agree_trans(a, argsp, r.invocations[j].args, args);
        assert(exit_fact_sourced(d, q, argsp, y));
        let s = choose|s: IntFactSource| #[trigger]
            exit_fact_source_valid(d, q, a, s) && no_writer_after(d, q, argsp, a, s);
        match s {
            IntFactSource::Post(_, _, _) => {
                lemma_past_from_post(d, r, n, f, xn, j - 1, s);
            },
            IntFactSource::Entry(x2) => {
                assert(passes(d, r, j - 1, a, args));
                assert(chain_from(d, r, j - 2, k, a, args)) by {
                    reveal(chain_from);
                    assert forall|i: int| j - 2 < i < k implies #[trigger] passes(
                        d,
                        r,
                        i,
                        a,
                        args,
                    ) by {
                        if i != j - 1 {
                            assert(j - 1 < i < k);
                        }
                    }
                }
                lemma_past_walk(d, r, n, f, xn, j - 1, x2 as int);
            },
            IntFactSource::Args => {
                assert(!exit_fact_source_valid(d, q, a, s));
            },
        }
    }
}

/// Fact `f` of op `n` is entry fact `x` of its invocation, carried from exit fact `y` of the
/// invocation before.
pub(crate) proof fn lemma_past_carried(d: Deployment, r: Run, n: int, f: int, x: nat, y: int)
    requires
        past_ctx(d, r),
        in_order_before(d, r, n),
        entry_fact(d, r, n, f, x),
        0 < r.trace.ops[n].step,
        0 <= y < exit_of(d, r, r.trace.ops[n].step - 1).len(),
        carried(d, r, r.trace.ops[n].step - 1, y, r.trace.ops[n].step as int, x as int),
    ensures
        op_entry_fact_holds(d, past_run(d, r), n, f),
{
    assert(entry_of(d, r, r.trace.ops[n].step as int)[x as int] == n_fact(d, r, n, f)) by {
        reveal(entry_fact);
        lemma_past_parts(d, r, n);
    }
    assert(chain_from(
        d,
        r,
        r.trace.ops[n].step - 1,
        r.trace.ops[n].step as int,
        n_fact(d, r, n, f),
        n_args(r, n),
    )) by {
        reveal(chain_from);
    }
    assert(0 <= x < entry_of(d, r, r.trace.ops[n].step as int).len()) by {
        reveal(entry_fact);
        lemma_past_parts(d, r, n);
    }
    lemma_past_walk(d, r, n, f, x, r.trace.ops[n].step as int, x as int);
}

} // verus!
