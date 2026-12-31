//! **What a fact carried from an earlier invocation is read with**: a fact that reads no byte holds
//! at every memory ([`lemma_no_byte_holds`]), and the op that established a carried fact ran,
//! finished and is logged before its reader ([`lemma_source_finished`],
//! [`lemma_stream_source_ran`]). The walk back over the invocations is `past_induction::carried`'s.
#![allow(unused_imports)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use crate::execution::memory::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::host_static::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use crate::execution::run::plan_edges::*;
use super::int_pre_step::*;
use super::own_args::*;
use super::ownership::*;
use super::holds::*;
use super::trace_frame::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- A fact that reads no byte
/// The first `k` words of a sum that has a value at `m` each have an address.
proof fn lemma_sum_words_addrs(m: Mem, args: Args, pt: Point, ws: Seq<(int, Word)>, k: nat)
    requires
        k <= ws.len(),
        sum_words(m, args, pt, ws, k) is Some,
    ensures
        forall|i: int| 0 <= i < k ==> word_addr(args, pt, (#[trigger] ws[i]).1) is Some,
    decreases k,
{
    if k > 0 {
        lemma_sum_words_addrs(m, args, pt, ws, (k - 1) as nat);
        assert(word_value(m, args, pt, ws[k - 1].1) is Some);
    }
}

/// A term that evaluates at some memory and reads no byte at `pt` has no word: an evaluating word
/// has an address, and a word with an address reads its bytes.
proof fn lemma_term_no_words(mf: Mem, args: Args, pt: Point, t: Affine)
    requires
        eval_affine(mf, args, pt, t) is Some,
        affine_reads(args, pt, t) == ISet::<Addr>::empty(),
    ensures
        t.words.len() == 0,
{
    if t.words.len() > 0 {
        lemma_sum_words_addrs(mf, args, pt, t.words, t.words.len());
        let w = t.words[0].1;
        let ad = word_addr(args, pt, w)->Some_0;
        assert(word_bytes(args, pt, w).contains(ad));
        assert(affine_reads(args, pt, t).contains(ad));
    }
}

/// Guards that are defined at some memory and read no byte at `pt` have no word, so they decide the
/// same at every memory.
proof fn lemma_guards_no_words(m: Mem, mf: Mem, args: Args, pt: Point, gs: Seq<Affine>)
    requires
        guards_defined(mf, args, pt, gs),
        guards_reads(args, pt, gs) == ISet::<Addr>::empty(),
    ensures
        forall|k: int| 0 <= k < gs.len() ==> (#[trigger] gs[k]).words.len() == 0,
        guards_defined(m, args, pt, gs),
        guards_hold(m, args, pt, gs) == guards_hold(mf, args, pt, gs),
{
    assert forall|k: int| 0 <= k < gs.len() implies (#[trigger] gs[k]).words.len() == 0
        && eval_affine(m, args, pt, gs[k]) == eval_affine(mf, args, pt, gs[k]) by {
        assert(eval_affine(mf, args, pt, gs[k]) is Some);
        assert(affine_reads(args, pt, gs[k]) =~= ISet::<Addr>::empty()) by {
            assert forall|x: Addr| !affine_reads(args, pt, gs[k]).contains(x) by {
                if affine_reads(args, pt, gs[k]).contains(x) {
                    assert(guards_reads(args, pt, gs).contains(x));
                }
            }
        }
        lemma_term_no_words(mf, args, pt, gs[k]);
        lemma_affine_no_words(m, mf, args, pt, gs[k]);
    }
}

/// One family of a fact that reads no byte at `m`, at a point of its box: its guards are wordless
/// and defined at `m`; if they hold there, its value is wordless and evaluates at `m`.
proof fn lemma_family_defined(m: Mem, mf: Mem, args: Args, fam: Family, pt: Point)
    requires
        in_box(args, pt, fam.rank, fam.bounds),
        guards_defined(mf, args, pt, fam.guards),
        eval_affine(mf, args, pt, fam.value) is Some,
        guards_reads(args, pt, fam.guards) == ISet::<Addr>::empty(),
        guards_hold(m, args, pt, fam.guards) ==> affine_reads(args, pt, fam.value) == ISet::<
            Addr,
        >::empty(),
    ensures
        forall|k: int| 0 <= k < fam.guards.len() ==> (#[trigger] fam.guards[k]).words.len() == 0,
        guards_defined(m, args, pt, fam.guards),
        guards_hold(m, args, pt, fam.guards) ==> fam.value.words.len() == 0 && eval_affine(
            m,
            args,
            pt,
            fam.value,
        ) is Some,
{
    lemma_guards_no_words(m, mf, args, pt, fam.guards);
    if guards_hold(m, args, pt, fam.guards) {
        lemma_term_no_words(mf, args, pt, fam.value);
        lemma_affine_no_words(m, mf, args, pt, fam.value);
    }
}

/// A family's guards read no byte at a point of its box, when all that they read there lies in an
/// empty set `g` (`guard_bytes`).
proof fn lemma_no_guard_reads(args: Args, fam: Family, pt: Point, g: ISet<Addr>)
    requires
        in_box(args, pt, fam.rank, fam.bounds),
        forall|x: Addr| guards_reads(args, pt, fam.guards).contains(x) ==> #[trigger] g.contains(x),
        g == ISet::<Addr>::empty(),
    ensures
        guards_reads(args, pt, fam.guards) == ISet::<Addr>::empty(),
{
    assert(guards_reads(args, pt, fam.guards) =~= ISet::<Addr>::empty()) by {
        assert forall|x: Addr| !guards_reads(args, pt, fam.guards).contains(x) by {
            if guards_reads(args, pt, fam.guards).contains(x) {
                assert(g.contains(x));
            }
        }
    }
}

/// A term reads no byte at a point, when all that it reads there lies in an empty set `fp` (a
/// fact's footprint).
proof fn lemma_no_value_reads(args: Args, pt: Point, t: Affine, fp: ISet<Addr>)
    requires
        forall|x: Addr| affine_reads(args, pt, t).contains(x) ==> #[trigger] fp.contains(x),
        fp == ISet::<Addr>::empty(),
    ensures
        affine_reads(args, pt, t) == ISet::<Addr>::empty(),
{
    assert(affine_reads(args, pt, t) =~= ISet::<Addr>::empty()) by {
        assert forall|x: Addr| !affine_reads(args, pt, t).contains(x) by {
            if affine_reads(args, pt, t).contains(x) {
                assert(fp.contains(x));
            }
        }
    }
}

/// A term that loads a word of some buffer has a word.
proof fn lemma_loads_word(t: Affine, b: BufferId)
    requires
        affine_uses_buffer(t, b),
    ensures
        t.words.len() > 0,
{
}

/// **An integer fact that reads no byte at `m` holds at `m`**, when its terms evaluate at a full
/// memory and it names a word: no guard reads a byte, so each is wordless and defined at `m`; a
/// live point would read the word; so no point is live.
pub proof fn lemma_no_byte_holds(m: Mem, mf: Mem, args: Args, a: MemAssert, b: BufferId)
    requires
        !(a is Stores),
        int_fact_defined(mf, args, a),
        guard_bytes(args, a) == ISet::<Addr>::empty(),
        footprint(m, args, a) == ISet::<Addr>::empty(),
        fact_loads(a, b),
    ensures
        holds(no_codecs(), m, args, IMap::empty(), a, IMap::empty()),
{
    reveal(int_fact_defined);
    let g = guard_bytes(args, a);
    let fp = footprint(m, args, a);
    match a {
        MemAssert::AllHold { rank, bounds, guards, conclusion } => {
            let fam = Family { rank, bounds, guards, value: conclusion };
            assert forall|pt: Point| #[trigger]
                in_box(args, pt, rank, bounds) implies guards_defined(m, args, pt, guards)
                && !guards_hold(m, args, pt, guards) by {
                lemma_no_guard_reads(args, fam, pt, g);
                if guards_hold(m, args, pt, guards) {
                    lemma_no_value_reads(args, pt, conclusion, fp);
                }
                lemma_family_defined(m, mf, args, fam, pt);
                if guards_hold(m, args, pt, guards) {
                    if affine_uses_buffer(conclusion, b) {
                        lemma_loads_word(conclusion, b);
                    } else {
                        let k = choose|k: int|
                            0 <= k < guards.len() && affine_uses_buffer(#[trigger] guards[k], b);
                        lemma_loads_word(guards[k], b);
                    }
                }
            }
        },
        MemAssert::Distinct { rank, bounds, guards, value } => {
            let fam = Family { rank, bounds, guards, value };
            assert forall|pt: Point| #[trigger]
                in_box(args, pt, rank, bounds) implies guards_defined(m, args, pt, guards)
                && !guards_hold(m, args, pt, guards) by {
                lemma_no_guard_reads(args, fam, pt, g);
                if guards_hold(m, args, pt, guards) {
                    lemma_no_value_reads(args, pt, value, fp);
                }
                lemma_family_defined(m, mf, args, fam, pt);
                if guards_hold(m, args, pt, guards) {
                    if affine_uses_buffer(value, b) {
                        lemma_loads_word(value, b);
                    } else {
                        let k = choose|k: int|
                            0 <= k < guards.len() && affine_uses_buffer(#[trigger] guards[k], b);
                        lemma_loads_word(guards[k], b);
                    }
                }
            }
        },
        MemAssert::Apart { left, right } => {
            assert forall|pt: Point| #[trigger]
                in_box(args, pt, left.rank, left.bounds) implies guards_defined(
                m,
                args,
                pt,
                left.guards,
            ) && (guards_hold(m, args, pt, left.guards) ==> left.value.words.len() == 0
                && eval_affine(m, args, pt, left.value) is Some) && forall|k: int|
                0 <= k < left.guards.len() ==> (#[trigger] left.guards[k]).words.len() == 0 by {
                lemma_no_guard_reads(args, left, pt, g);
                if guards_hold(m, args, pt, left.guards) {
                    lemma_no_value_reads(args, pt, left.value, fp);
                }
                lemma_family_defined(m, mf, args, left, pt);
            }
            assert forall|pt: Point| #[trigger]
                in_box(args, pt, right.rank, right.bounds) implies guards_defined(
                m,
                args,
                pt,
                right.guards,
            ) && (guards_hold(m, args, pt, right.guards) ==> right.value.words.len() == 0
                && eval_affine(m, args, pt, right.value) is Some) && forall|k: int|
                0 <= k < right.guards.len() ==> (#[trigger] right.guards[k]).words.len() == 0 by {
                lemma_no_guard_reads(args, right, pt, g);
                if guards_hold(m, args, pt, right.guards) {
                    lemma_no_value_reads(args, pt, right.value, fp);
                }
                lemma_family_defined(m, mf, args, right, pt);
            }
            assert forall|p1: Point, p2: Point| #[trigger]
                in_box(args, p1, left.rank, left.bounds) && #[trigger] in_box(
                    args,
                    p2,
                    right.rank,
                    right.bounds,
                ) && guards_hold(m, args, p1, left.guards) && guards_hold(
                    m,
                    args,
                    p2,
                    right.guards,
                ) implies false by {
                if affine_uses_buffer(left.value, b) {
                    lemma_loads_word(left.value, b);
                } else if affine_uses_buffer(right.value, b) {
                    lemma_loads_word(right.value, b);
                } else if exists|k: int|
                    0 <= k < left.guards.len() && affine_uses_buffer(#[trigger] left.guards[k], b) {
                    let k = choose|k: int|
                        0 <= k < left.guards.len() && affine_uses_buffer(
                            #[trigger] left.guards[k],
                            b,
                        );
                    lemma_loads_word(left.guards[k], b);
                } else {
                    let k = choose|k: int|
                        0 <= k < right.guards.len() && affine_uses_buffer(
                            #[trigger] right.guards[k],
                            b,
                        );
                    lemma_loads_word(right.guards[k], b);
                }
            }
        },
        MemAssert::Stores { .. } => {},
    }
}

// ---------------------------------------------------------------- The source op, and why it runs
// first
/// Two entries of one log naming occurrences of different invocations come in invocation order.
pub(crate) proof fn lemma_logged_invocation_order(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    n1: int,
    n2: int,
    e1: EventRef,
    e2: EventRef,
)
    requires
        submission_prefix_rules(d, r),
        logged(r.logs, dev, n1, e1),
        logged(r.logs, dev, n2, e2),
        e1.step < e2.step,
    ensures
        n1 < n2,
{
    lemma_submission_prefix_rules(d, r);
    reveal(entry_has);
    reveal(logs_ordered);
    if n2 < n1 {
        assert(ref_lt(e2, e1));
    } else if n1 == n2 {
        match r.logs[dev][n1] {
            Submission::Op { .. } => {},
            Submission::Replay { launches: at, .. } => {
                let k1 = choose|k1: int| 0 <= k1 < at.len() && (#[trigger] at[k1]).0 == e1;
                let k2 = choose|k2: int| 0 <= k2 < at.len() && (#[trigger] at[k2]).0 == e2;
                assert(at[k1].0.step == at[0].0.step && at[k2].0.step == at[0].0.step);
            },
            Submission::Saw { .. } => {},
        }
    }
}

/// A live source that finished on one of its parts finished (it states an integer fact at its end,
/// so it has one launch).
pub(crate) proof fn lemma_source_finished(
    d: Deployment,
    r: Run,
    si: int,
    e1: EventRef,
    xd: DeviceId,
    g: int,
)
    requires
        walk_ctx(d, r),
        live_ok(d, r),
        device_trace_wf_ok(d, r),
        plans_have_contracts(d),
        0 <= si < r.trace.ops.len(),
        op_ref(r.trace.ops[si]) == e1,
        is_event(d, r, e1),
        0 <= g < event_of(d, r, e1).int_post.len(),
        parts(d, r, e1).contains(xd),
        !r.trace.ops[si].unfinished.contains(xd),
    ensures
        finished(r.trace.ops[si]),
{
    reveal(walk_ctx);
    reveal(live_ok);
    assert(unfinished_in_parts(d, r));
    lemma_post_op_finished(d, r, si, xd);
}

/// A device part of an event of an invocation that is not the last one is logged.
pub(crate) proof fn lemma_invocations_logged_at(
    d: Deployment,
    r: Run,
    e: EventRef,
    dev: DeviceId,
) -> (n: int)
    requires
        live_ok(d, r),
        e.step + 1 < r.invocations.len(),
        e.unit < r.invocations[e.step as int].units.len(),
        e.local < r.invocations[e.step as int].units[e.unit as int].events.len(),
        parts(d, r, e).contains(dev),
        !is_host(d.devices, dev),
    ensures
        logged(r.logs, dev, n, e),
{
    let e0 = EventRef {
        step: e.step as int as nat,
        unit: e.unit as int as nat,
        local: e.local as int as nat,
    };
    assert(e0 == e);
    lemma_invocations_logged_ints(d, r, e.step as int, e.unit as int, e.local as int, dev);
    choose|n: int| #[trigger] logged(r.logs, dev, n, e)
}

/// `invocations_logged` at one event, given by its integer indices (so the quantifier's trigger
/// matches).
proof fn lemma_invocations_logged_ints(
    d: Deployment,
    r: Run,
    k2: int,
    u: int,
    j: int,
    dev: DeviceId,
)
    requires
        live_ok(d, r),
        0 <= k2 && k2 + 1 < r.invocations.len(),
        0 <= u < r.invocations[k2].units.len(),
        0 <= j < r.invocations[k2].units[u].events.len(),
        parts(d, r, EventRef { step: k2 as nat, unit: u as nat, local: j as nat }).contains(dev),
        !is_host(d.devices, dev),
    ensures
        exists|n: int| #[trigger]
            logged(r.logs, dev, n, EventRef { step: k2 as nat, unit: u as nat, local: j as nat }),
{
    reveal(live_ok);
    reveal(invocations_logged);
}

/// A trace op's part on a device is logged (the vendor's assumption, under our duties).
pub(crate) proof fn lemma_device_part_logged(d: Deployment, r: Run, n: int, dev: DeviceId) -> (n2:
    int)
    requires
        walk_ctx(d, r),
        0 <= n < r.trace.ops.len(),
        parts(d, r, op_ref(r.trace.ops[n])).contains(dev),
        !is_host(d.devices, dev),
    ensures
        logged(r.logs, dev, n2, op_ref(r.trace.ops[n])),
{
    reveal(walk_ctx);
    choose|n2: int| #[trigger]
        logged(r.logs, dev, n2, op_ref(r.trace.ops[n])) && entry_ran(d, r, dev, n2, r.trace.ops[n])
}

/// An earlier entry of a GPU's log on the same stream is a stream predecessor of a later one, so
/// its occurrence ran before op `n`.
pub(crate) proof fn lemma_stream_source_ran(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    n1: int,
    n2: int,
    e1: EventRef,
    n: int,
) -> (si: int)
    requires
        walk_ctx(d, r),
        0 <= n < r.trace.ops.len(),
        !is_host(d.devices, dev),
        n1 < n2,
        logged(r.logs, dev, n1, e1),
        logged(r.logs, dev, n2, op_ref(r.trace.ops[n])),
        entry_stream(r.logs[dev][n1]) == entry_stream(r.logs[dev][n2]),
    ensures
        0 <= si < n,
        op_ref(r.trace.ops[si]) == e1,
        !r.trace.ops[si].unfinished.contains(dev),
{
    reveal(walk_ctx);
    let (a, b) = ((e1, dev), (op_ref(r.trace.ops[n]), dev));
    assert(stream_wait(r.logs, a, b)) by {
        reveal(stream_wait);
        assert(logged(r.logs, a.1, n1, a.0) && logged(r.logs, b.1, n2, b.0));
        assert(entry_stream(r.logs[a.1][n1]) == entry_stream(r.logs[a.1][n2]));
    }
    assert(device_order_wait(r.logs, (e1, dev), (op_ref(r.trace.ops[n]), dev)));
    reveal(device_waits_ran);
    choose|si: int|
        0 <= si < n && #[trigger] op_ref(r.trace.ops[si]) == e1
            && !r.trace.ops[si].unfinished.contains(dev)
}

} // verus!
