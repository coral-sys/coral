//! Proof of `crate::execution::run::lemma_carry`. Private to `execution::run`.
//! `lemma_carry`, the plan-switch rule: a fact carried from invocation `j`'s exit to
//! invocation `k`'s entry holds there. The invocations in between store nothing into its footprint
//! (`protected`); each invocation event changes memory only at its stores (`invocations_replay`
//! through the op `device_trace_submits_ok` gives it); so memory agrees on the footprint and
//! `lemma_frame` carries the fact; then a `Stores` re-attaches by `lemma_select` and an integer
//! fact switches arguments by `args_agree_for`.
#![allow(unused_imports)]
use coral_spec::execution::plan_verifier::*;
use crate::execution::kernel_contract::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use crate::execution::memory::*;
use coral_spec::execution::memory::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Agreement on a set chains.
pub proof fn lemma_agree_trans(m0: Mem, m1: Mem, m2: Mem, s: ISet<Addr>)
    requires
        agree_on(m0, m1, s),
        agree_on(m1, m2, s),
    ensures
        agree_on(m0, m2, s),
{
}

/// Agreement on a set holds on every subset.
pub proof fn lemma_agree_sub(m0: Mem, m1: Mem, s: ISet<Addr>, t: ISet<Addr>)
    requires
        agree_on(m0, m1, s),
        t.subset_of(s),
    ensures
        agree_on(m0, m1, t),
{
}

/// One invocation event changes memory only at its stores: its trace op exists
/// (`device_trace_submits_ok`), and the invocation replays it (`invocations_replay`, in `run_wf`).
pub proof fn lemma_event_keeps(d: Deployment, r: Run, k2: int, u: int, e: int)
    requires
        run_wf(d, r),
        device_trace_submits_ok(d, r),
        0 <= k2 < r.invocations.len(),
        0 <= u < r.invocations[k2].units.len(),
        0 <= e < r.invocations[k2].units[u].events.len(),
    ensures
        agree_on(
            r.invocations[k2].units[u].events[e].m0,
            r.invocations[k2].units[u].events[e].m1,
            r.invocations[k2].units[u].events[e].stores.complement(),
        ),
{
    lemma_event_op(d, r, r.invocations.len() - 1, k2, u, e);
    let ev = r.invocations[k2].units[u].events[e];
    assert(exists|i: int|
        0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == k2 && r.trace.ops[i].unit
            == u && r.trace.ops[i].local == e);
    let i = choose|i: int|
        0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == k2 && r.trace.ops[i].unit
            == u && r.trace.ops[i].local == e;
    let op = r.trace.ops[i];
    assert(invocations_replay(d, r));
    assert(ev.stores == op.event.stores && ev.m1 == apply(ev.m0, op.event));
}

/// Unit `u` of invocation `k2` keeps `fp` through its first `n` events when none of them stores
/// into it.
proof fn lemma_unit_keeps(d: Deployment, r: Run, k2: int, u: int, fp: ISet<Addr>, n: nat)
    requires
        run_wf(d, r),
        device_trace_submits_ok(d, r),
        0 <= k2 < r.invocations.len(),
        0 <= u < r.invocations[k2].units.len(),
        1 <= n <= r.invocations[k2].units[u].events.len(),
        forall|e: int|
            0 <= e < r.invocations[k2].units[u].events.len() ==> (
            #[trigger] r.invocations[k2].units[u].events[e]).stores.disjoint(fp),
    ensures
        agree_on(
            entry(r.invocations[k2].units[u]),
            r.invocations[k2].units[u].events[n - 1].m1,
            fp,
        ),
    decreases n,
{
    let evs = r.invocations[k2].units[u].events;
    assert(invocation_shape_ok(d, r.invocations[k2]));
    assert(event_chain_ok(r.invocations[k2].units[u]));
    let j = n - 1;
    lemma_event_keeps(d, r, k2, u, j);
    assert(evs[j].stores.disjoint(fp));
    lemma_agree_sub(evs[j].m0, evs[j].m1, evs[j].stores.complement(), fp);
    if n > 1 {
        lemma_unit_keeps(d, r, k2, u, fp, (n - 1) as nat);
        assert(evs[j - 1].m1 == evs[j].m0);
        lemma_agree_trans(entry(r.invocations[k2].units[u]), evs[j].m0, evs[j].m1, fp);
    }
}

/// Invocation `k2` keeps `fp` through its first `n` units when no event of it stores into it.
proof fn lemma_units_keep(d: Deployment, r: Run, k2: int, fp: ISet<Addr>, n: nat)
    requires
        run_wf(d, r),
        device_trace_submits_ok(d, r),
        0 <= k2 < r.invocations.len(),
        1 <= n <= r.invocations[k2].units.len(),
        forall|u: int, e: int|
            0 <= u < r.invocations[k2].units.len() && 0 <= e
                < r.invocations[k2].units[u].events.len() ==> (
            #[trigger] r.invocations[k2].units[u].events[e]).stores.disjoint(fp),
    ensures
        agree_on(invocation_entry(r.invocations[k2]), exit(r.invocations[k2].units[n - 1]), fp),
    decreases n,
{
    let st = r.invocations[k2];
    assert(invocation_shape_ok(d, st));
    let u = n - 1;
    assert(event_chain_ok(st.units[u]));
    lemma_unit_keeps(d, r, k2, u, fp, st.units[u].events.len());
    if n > 1 {
        lemma_units_keep(d, r, k2, fp, (n - 1) as nat);
        assert(exit(st.units[u - 1]) == entry(st.units[u]));
        lemma_agree_trans(invocation_entry(st), entry(st.units[u]), exit(st.units[u]), fp);
    }
}

/// An invocation whose events store nothing into `fp` keeps it from its entry to its exit.
pub proof fn lemma_invocation_keeps(d: Deployment, r: Run, k2: int, fp: ISet<Addr>)
    requires
        run_wf(d, r),
        device_trace_submits_ok(d, r),
        0 <= k2 < r.invocations.len(),
        forall|u: int, e: int|
            0 <= u < r.invocations[k2].units.len() && 0 <= e
                < r.invocations[k2].units[u].events.len() ==> (
            #[trigger] r.invocations[k2].units[u].events[e]).stores.disjoint(fp),
    ensures
        agree_on(invocation_entry(r.invocations[k2]), invocation_exit(r.invocations[k2]), fp),
{
    assert(invocation_shape_ok(d, r.invocations[k2]));
    lemma_units_keep(d, r, k2, fp, r.invocations[k2].units.len());
}

/// The invocations strictly between `j` and `k` keep a protected footprint: memory agrees on it
/// from `j`'s exit to `k`'s entry. `device_trace_submits_ok` and `invocations_replay` are only
/// passed along, so they are hidden: open, they can take the solver past its limit.
#[verifier::spinoff_prover]
pub proof fn lemma_invocations_keep(d: Deployment, r: Run, j: int, k: int, fp: ISet<Addr>)
    requires
        run_wf(d, r),
        device_trace_submits_ok(d, r),
        0 <= j < k < r.invocations.len(),
        protected(r, j, k, fp),
    ensures
        agree_on(invocation_exit(r.invocations[j]), invocation_entry(r.invocations[k]), fp),
    decreases k - j,
{
    hide(device_trace_submits_ok);
    hide(invocations_replay);
    assert(invocations_ok(d, r));
    assert(invocation_exit(r.invocations[k - 1]) == invocation_entry(r.invocations[k]));
    if k > j + 1 {
        assert(protected(r, j, k - 1, fp));
        lemma_invocations_keep(d, r, j, k - 1, fp);
        assert forall|u: int, e: int|
            0 <= u < r.invocations[k - 1].units.len() && 0 <= e < r.invocations[k
                - 1].units[u].events.len() implies (#[trigger] r.invocations[k
            - 1].units[u].events[e]).stores.disjoint(fp) by {
            assert(j < k - 1 < k);
        }
        lemma_invocation_keeps(d, r, k - 1, fp);
        lemma_agree_trans(
            invocation_exit(r.invocations[j]),
            invocation_entry(r.invocations[k - 1]),
            invocation_exit(r.invocations[k - 1]),
            fp,
        );
    }
}

/// The two argument invocations agree on parameter `p` (both lack it, or both hold the same value).
pub open spec fn param_agrees(args0: Args, args1: Args, p: ParamId) -> bool {
    args0.ints.contains_key(p) == args1.ints.contains_key(p) && (args0.ints.contains_key(p)
        ==> args0.ints[p] == args1.ints[p])
}

/// The two argument invocations agree on buffer base `b`.
pub open spec fn buffer_agrees(args0: Args, args1: Args, b: BufferId) -> bool {
    args0.base.contains_key(b) == args1.base.contains_key(b) && (args0.base.contains_key(b)
        ==> args0.base[b] == args1.base[b])
}

pub open spec fn linear_agrees(args0: Args, args1: Args, l: Linear) -> bool {
    forall|p: ParamId| #[trigger] linear_uses_param(l, p) ==> param_agrees(args0, args1, p)
}

pub open spec fn affine_agrees(args0: Args, args1: Args, a: Affine) -> bool {
    &&& forall|p: ParamId| #[trigger] affine_uses_param(a, p) ==> param_agrees(args0, args1, p)
    &&& forall|b: BufferId| #[trigger] affine_uses_buffer(a, b) ==> buffer_agrees(args0, args1, b)
}

proof fn lemma_terms_agree(args0: Args, args1: Args, pt: Point, l: Linear, n: nat)
    requires
        n <= l.terms.len(),
        linear_agrees(args0, args1, l),
    ensures
        sum_terms(args0, pt, l.terms, n) == sum_terms(args1, pt, l.terms, n),
    decreases n,
{
    if n > 0 {
        lemma_terms_agree(args0, args1, pt, l, (n - 1) as nat);
        let t = n - 1;
        match l.terms[t].1 {
            Var::Param(p) => {
                assert(linear_uses_param(l, p));
                assert(param_agrees(args0, args1, p));
            },
            _ => {},
        }
        assert(var_val(args0, pt, l.terms[t].1) == var_val(args1, pt, l.terms[t].1));
    }
}

proof fn lemma_strides_agree(args0: Args, args1: Args, pt: Point, l: Linear, n: nat)
    requires
        n <= l.stride_terms.len(),
        linear_agrees(args0, args1, l),
    ensures
        sum_strides(args0, pt, l.stride_terms, n) == sum_strides(args1, pt, l.stride_terms, n),
    decreases n,
{
    if n > 0 {
        lemma_strides_agree(args0, args1, pt, l, (n - 1) as nat);
        let t = n - 1;
        let p = l.stride_terms[t].1;
        assert(linear_uses_param(l, p));
        assert(param_agrees(args0, args1, p));
        assert(var_val(args0, pt, Var::Param(p)) == var_val(args1, pt, Var::Param(p)));
    }
}

/// A linear term evaluates the same under argument invocations that agree on its parameters.
pub proof fn lemma_linear_agree(args0: Args, args1: Args, pt: Point, l: Linear)
    requires
        linear_agrees(args0, args1, l),
    ensures
        eval_linear(args0, pt, l) == eval_linear(args1, pt, l),
{
    lemma_terms_agree(args0, args1, pt, l, l.terms.len());
    lemma_strides_agree(args0, args1, pt, l, l.stride_terms.len());
}

proof fn lemma_words_agree(m: Mem, args0: Args, args1: Args, pt: Point, a: Affine, n: nat)
    requires
        n <= a.words.len(),
        affine_agrees(args0, args1, a),
    ensures
        sum_words(m, args0, pt, a.words, n) == sum_words(m, args1, pt, a.words, n),
    decreases n,
{
    if n > 0 {
        lemma_words_agree(m, args0, args1, pt, a, (n - 1) as nat);
        let w = a.words[n - 1].1;
        assert(affine_uses_buffer(a, w.buffer));
        assert(buffer_agrees(args0, args1, w.buffer));
        assert forall|p: ParamId| #[trigger] linear_uses_param(w.index, p) implies param_agrees(
            args0,
            args1,
            p,
        ) by {
            assert(linear_uses_param(a.words[n - 1].1.index, p));
            assert(affine_uses_param(a, p));
        }
        lemma_linear_agree(args0, args1, pt, w.index);
        assert(word_addr(args0, pt, w) == word_addr(args1, pt, w));
        assert(word_value(m, args0, pt, w) == word_value(m, args1, pt, w));
    }
}

/// An affine term evaluates the same under argument invocations that agree on its parameters and
/// word buffers.
pub proof fn lemma_affine_agree(m: Mem, args0: Args, args1: Args, pt: Point, a: Affine)
    requires
        affine_agrees(args0, args1, a),
    ensures
        eval_affine(m, args0, pt, a) == eval_affine(m, args1, pt, a),
{
    assert forall|p: ParamId| #[trigger] linear_uses_param(a.linear, p) implies param_agrees(
        args0,
        args1,
        p,
    ) by {
        assert(affine_uses_param(a, p));
    }
    lemma_linear_agree(args0, args1, pt, a.linear);
    lemma_words_agree(m, args0, args1, pt, a, a.words.len());
}

/// Box, guards and an affine term of an integer fact read the same under agreeing arguments.
pub(crate) proof fn lemma_box_guards_agree(
    m: Mem,
    args0: Args,
    args1: Args,
    pt: Point,
    rank: nat,
    bounds: Seq<Linear>,
    guards: Seq<Affine>,
    c: Affine,
)
    requires
        forall|k: int| 0 <= k < bounds.len() ==> linear_agrees(args0, args1, #[trigger] bounds[k]),
        forall|k: int| 0 <= k < guards.len() ==> affine_agrees(args0, args1, #[trigger] guards[k]),
        affine_agrees(args0, args1, c),
    ensures
        in_box(args0, pt, rank, bounds) == in_box(args1, pt, rank, bounds),
        guards_defined(m, args0, pt, guards) == guards_defined(m, args1, pt, guards),
        guards_hold(m, args0, pt, guards) == guards_hold(m, args1, pt, guards),
        eval_affine(m, args0, pt, c) == eval_affine(m, args1, pt, c),
{
    assert forall|k: int| 0 <= k < bounds.len() implies eval_linear(args0, pt, bounds[k])
        == eval_linear(args1, pt, bounds[k]) by {
        lemma_linear_agree(args0, args1, pt, bounds[k]);
    }
    assert forall|k: int| 0 <= k < guards.len() implies eval_affine(m, args0, pt, guards[k])
        == eval_affine(m, args1, pt, guards[k]) by {
        lemma_affine_agree(m, args0, args1, pt, guards[k]);
    }
    lemma_affine_agree(m, args0, args1, pt, c);
    assert(in_box(args0, pt, rank, bounds) == in_box(args1, pt, rank, bounds));
    assert(guards_defined(m, args0, pt, guards) == guards_defined(m, args1, pt, guards));
    assert(guards_hold(m, args0, pt, guards) == guards_hold(m, args1, pt, guards));
}

/// The fields of an integer fact each agree, from `args_agree_for`.
pub(crate) proof fn lemma_fields_agree(
    args0: Args,
    args1: Args,
    bounds: Seq<Linear>,
    guards: Seq<Affine>,
    c: Affine,
    a: MemAssert,
)
    requires
        a == (MemAssert::AllHold { rank: a->AllHold_rank, bounds, guards, conclusion: c }) || a == (
        MemAssert::Distinct { rank: a->Distinct_rank, bounds, guards, value: c }),
        args_agree_for(a, args0, args1),
    ensures
        forall|k: int| 0 <= k < bounds.len() ==> linear_agrees(args0, args1, #[trigger] bounds[k]),
        forall|k: int| 0 <= k < guards.len() ==> affine_agrees(args0, args1, #[trigger] guards[k]),
        affine_agrees(args0, args1, c),
{
    assert forall|k: int| 0 <= k < bounds.len() implies linear_agrees(
        args0,
        args1,
        #[trigger] bounds[k],
    ) by {
        assert forall|p: ParamId| #[trigger] linear_uses_param(bounds[k], p) implies param_agrees(
            args0,
            args1,
            p,
        ) by {
            if a is AllHold {
                assert(a->AllHold_bounds[k] == bounds[k]);
            } else {
                assert(a->Distinct_bounds[k] == bounds[k]);
            }
            assert(assert_uses_param(a, p));
        }
    }
    assert forall|k: int| 0 <= k < guards.len() implies affine_agrees(
        args0,
        args1,
        #[trigger] guards[k],
    ) by {
        assert forall|p: ParamId| #[trigger] affine_uses_param(guards[k], p) implies param_agrees(
            args0,
            args1,
            p,
        ) by {
            if a is AllHold {
                assert(a->AllHold_guards[k] == guards[k]);
            } else {
                assert(a->Distinct_guards[k] == guards[k]);
            }
            assert(assert_uses_param(a, p));
        }
        assert forall|b: BufferId| #[trigger]
            affine_uses_buffer(guards[k], b) implies buffer_agrees(args0, args1, b) by {
            if a is AllHold {
                assert(a->AllHold_guards[k] == guards[k]);
            } else {
                assert(a->Distinct_guards[k] == guards[k]);
            }
            assert(assert_uses_buffer(a, b));
        }
    }
    assert forall|p: ParamId| #[trigger] affine_uses_param(c, p) implies param_agrees(
        args0,
        args1,
        p,
    ) by {
        if a is AllHold {
            assert(a->AllHold_conclusion == c);
        } else {
            assert(a->Distinct_value == c);
        }
        assert(assert_uses_param(a, p));
    }
    assert forall|b: BufferId| #[trigger] affine_uses_buffer(c, b) implies buffer_agrees(
        args0,
        args1,
        b,
    ) by {
        if a is AllHold {
            assert(a->AllHold_conclusion == c);
        } else {
            assert(a->Distinct_value == c);
        }
        assert(assert_uses_buffer(a, b));
    }
}

/// An integer fact switches arguments when the arguments agree on every parameter and buffer it
/// mentions (it reads no codec, name or valuation).
pub proof fn lemma_int_args(
    cx: CodecEnv,
    m: Mem,
    args0: Args,
    names0: Names,
    args1: Args,
    names1: Names,
    a: MemAssert,
    env: Env,
)
    requires
        !(a is Stores),
        args_agree_for(a, args0, args1),
        holds(cx, m, args0, names0, a, env),
    ensures
        holds(cx, m, args1, names1, a, env),
{
    match a {
        MemAssert::AllHold { rank, bounds, guards, conclusion } => {
            lemma_fields_agree(args0, args1, bounds, guards, conclusion, a);
            assert forall|pt: Point| #[trigger]
                in_box(args1, pt, rank, bounds) implies guards_defined(m, args1, pt, guards) && (
            guards_hold(m, args1, pt, guards) ==> match eval_affine(m, args1, pt, conclusion) {
                Some(c) => c >= 0,
                None => false,
            }) by {
                lemma_box_guards_agree(m, args0, args1, pt, rank, bounds, guards, conclusion);
                assert(in_box(args0, pt, rank, bounds));
            }
        },
        MemAssert::Distinct { rank, bounds, guards, value } => {
            lemma_fields_agree(args0, args1, bounds, guards, value, a);
            assert forall|pt: Point| #[trigger]
                in_box(args1, pt, rank, bounds) implies guards_defined(m, args1, pt, guards) && (
            guards_hold(m, args1, pt, guards) ==> eval_affine(m, args1, pt, value) is Some) by {
                lemma_box_guards_agree(m, args0, args1, pt, rank, bounds, guards, value);
                assert(in_box(args0, pt, rank, bounds));
            }
            assert forall|p1: Point, p2: Point| #[trigger]
                in_box(args1, p1, rank, bounds) && #[trigger] in_box(args1, p2, rank, bounds) && p1
                    != p2 && guards_hold(m, args1, p1, guards) && guards_hold(
                    m,
                    args1,
                    p2,
                    guards,
                ) implies eval_affine(m, args1, p1, value) != eval_affine(m, args1, p2, value) by {
                lemma_box_guards_agree(m, args0, args1, p1, rank, bounds, guards, value);
                lemma_box_guards_agree(m, args0, args1, p2, rank, bounds, guards, value);
                assert(in_box(args0, p1, rank, bounds) && in_box(args0, p2, rank, bounds));
            }
        },
        MemAssert::Apart { left, right } => {
            lemma_family_agree(args0, args1, left, a);
            lemma_family_agree(args0, args1, right, a);
            assert forall|pt: Point| #[trigger]
                in_box(args1, pt, left.rank, left.bounds) implies guards_defined(
                m,
                args1,
                pt,
                left.guards,
            ) && (guards_hold(m, args1, pt, left.guards) ==> eval_affine(
                m,
                args1,
                pt,
                left.value,
            ) is Some) by {
                lemma_box_guards_agree(
                    m,
                    args0,
                    args1,
                    pt,
                    left.rank,
                    left.bounds,
                    left.guards,
                    left.value,
                );
                assert(in_box(args0, pt, left.rank, left.bounds));
            }
            assert forall|pt: Point| #[trigger]
                in_box(args1, pt, right.rank, right.bounds) implies guards_defined(
                m,
                args1,
                pt,
                right.guards,
            ) && (guards_hold(m, args1, pt, right.guards) ==> eval_affine(
                m,
                args1,
                pt,
                right.value,
            ) is Some) by {
                lemma_box_guards_agree(
                    m,
                    args0,
                    args1,
                    pt,
                    right.rank,
                    right.bounds,
                    right.guards,
                    right.value,
                );
                assert(in_box(args0, pt, right.rank, right.bounds));
            }
            assert forall|p1: Point, p2: Point| #[trigger]
                in_box(args1, p1, left.rank, left.bounds) && #[trigger] in_box(
                    args1,
                    p2,
                    right.rank,
                    right.bounds,
                ) && guards_hold(m, args1, p1, left.guards) && guards_hold(
                    m,
                    args1,
                    p2,
                    right.guards,
                ) implies eval_affine(m, args1, p1, left.value) != eval_affine(
                m,
                args1,
                p2,
                right.value,
            ) by {
                lemma_box_guards_agree(
                    m,
                    args0,
                    args1,
                    p1,
                    left.rank,
                    left.bounds,
                    left.guards,
                    left.value,
                );
                lemma_box_guards_agree(
                    m,
                    args0,
                    args1,
                    p2,
                    right.rank,
                    right.bounds,
                    right.guards,
                    right.value,
                );
                assert(in_box(args0, p1, left.rank, left.bounds) && in_box(
                    args0,
                    p2,
                    right.rank,
                    right.bounds,
                ));
            }
        },
        MemAssert::Stores { .. } => {},
    }
}

/// The fields of one family of an `Apart` fact each agree, from `args_agree_for`.
pub(crate) proof fn lemma_family_agree(args0: Args, args1: Args, f: Family, a: MemAssert)
    requires
        a is Apart,
        f == a->Apart_left || f == a->Apart_right,
        args_agree_for(a, args0, args1),
    ensures
        forall|k: int|
            0 <= k < f.bounds.len() ==> linear_agrees(args0, args1, #[trigger] f.bounds[k]),
        forall|k: int|
            0 <= k < f.guards.len() ==> affine_agrees(args0, args1, #[trigger] f.guards[k]),
        affine_agrees(args0, args1, f.value),
{
    reveal(family_uses_param);
    reveal(family_uses_buffer);
    assert forall|k: int| 0 <= k < f.bounds.len() implies linear_agrees(
        args0,
        args1,
        #[trigger] f.bounds[k],
    ) by {
        assert forall|p: ParamId| #[trigger] linear_uses_param(f.bounds[k], p) implies param_agrees(
            args0,
            args1,
            p,
        ) by {
            assert(family_uses_param(f, p));
            assert(assert_uses_param(a, p));
        }
    }
    assert forall|k: int| 0 <= k < f.guards.len() implies affine_agrees(
        args0,
        args1,
        #[trigger] f.guards[k],
    ) by {
        assert forall|p: ParamId| #[trigger] affine_uses_param(f.guards[k], p) implies param_agrees(
            args0,
            args1,
            p,
        ) by {
            assert(family_uses_param(f, p));
            assert(assert_uses_param(a, p));
        }
        assert forall|b: BufferId| #[trigger]
            affine_uses_buffer(f.guards[k], b) implies buffer_agrees(args0, args1, b) by {
            assert(family_uses_buffer(f, b));
            assert(assert_uses_buffer(a, b));
        }
    }
    assert forall|p: ParamId| #[trigger] affine_uses_param(f.value, p) implies param_agrees(
        args0,
        args1,
        p,
    ) by {
        assert(family_uses_param(f, p));
        assert(assert_uses_param(a, p));
    }
    assert forall|b: BufferId| #[trigger] affine_uses_buffer(f.value, b) implies buffer_agrees(
        args0,
        args1,
        b,
    ) by {
        assert(family_uses_buffer(f, b));
        assert(assert_uses_buffer(a, b));
    }
}

/// What `lemma_carry` states, proved.
pub proof fn lemma_carry_proof(
    cx: CodecEnv,
    d: Deployment,
    r: Run,
    j: int,
    y: int,
    k: int,
    x: int,
    env: Env,
)
    requires
        run_wf(d, r),
        device_trace_wf(r.trace),
        device_trace_submits_ok(d, r),
        0 <= j < k < r.invocations.len(),
        0 <= y < exit_of(d, r, j).len(),
        0 <= x < entry_of(d, r, k).len(),
        carried(d, r, j, y, k, x),
        holds(
            cx,
            invocation_exit(r.invocations[j]),
            r.invocations[j].args,
            r.invocations[j].names,
            exit_of(d, r, j)[y],
            env,
        ),
    ensures
        holds(
            cx,
            invocation_entry(r.invocations[k]),
            r.invocations[k].args,
            r.invocations[k].names,
            entry_of(d, r, k)[x],
            env,
        ),
{
    let a0 = exit_of(d, r, j)[y];
    let a1 = entry_of(d, r, k)[x];
    let mj = invocation_exit(r.invocations[j]);
    let mk = invocation_entry(r.invocations[k]);
    let fp = footprint(mj, r.invocations[j].args, a0);
    lemma_invocations_keep(d, r, j, k, fp);
    lemma_frame(cx, mj, mk, r.invocations[j].args, r.invocations[j].names, a0, env);
    match (a0, a1) {
        (
            MemAssert::Stores { view: v0, target: t0 },
            MemAssert::Stores { view: v1, target: t1 },
        ) => {
            lemma_select(
                cx,
                mk,
                r.invocations[j].args,
                r.invocations[j].names,
                v0,
                t0,
                r.invocations[k].args,
                r.invocations[k].names,
                v1,
                t1,
                env,
            );
        },
        _ => {
            assert(a0 == a1 && args_agree_for(a0, r.invocations[j].args, r.invocations[k].args));
            lemma_int_args(
                cx,
                mk,
                r.invocations[j].args,
                r.invocations[j].names,
                r.invocations[k].args,
                r.invocations[k].names,
                a0,
                env,
            );
        },
    }
}

} // verus!
