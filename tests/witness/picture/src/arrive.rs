//! **What the client sent is what the GPU read** (`lemma_arrived`: `ingress_ok`): the bytes at the
//! picture's place before its step are the numbers that came in there, and so are the words and the
//! weights.
use crate::{data::*, run::*, steps::*, units::*, views::*};
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The value of leaf `n` at step `s`: the word, the picture or the weights.
pub open spec fn leaf_at(s: nat, n: nat) -> Tensor {
    if n == 2 {
        seq![1real, 2real]
    } else {
        from_outside(ValueId { step: StepId(s), node: node(n) })->0
    }
}

/// Each leaf of a step has its value, of the length that the graph gives it.
proof fn lemma_leaf_value(s: nat, n: nat)
    requires
        s < 5 && n < 3 && in_stage(stage_of(s).0, n),
    ensures
        leaf_env(deployment(), run()).contains_key(ValueId { step: StepId(s), node: node(n) }),
        leaf_env(deployment(), run())[(ValueId { step: StepId(s), node: node(n) })] == Outcome::Ok(
            leaf_at(s, n),
        ) && leaf_at(s, n).len() == len_of(n),
{
    lemma_no_rewrite();
}

/// A number at the place of record `k`'s leaves is that of the leaf that its key names.
proof fn lemma_leaf_number(k: nat, p: TensorPlace, i: int, j: int, e: int) -> (s: nat)
    requires
        k < 3 && p == input_at(k, 0) && has(p, i, j, e),
    ensures
        s < 5 && p.node < 3 && in_stage(stage_of(s).0, p.node) && name_of(
            k,
            ItemKey { group: p.group, index: key_at(p, i, j) },
        ) == Some(StepId(s)),
        0 <= e < leaf_at(s, p.node).len() && leaf_at(s, p.node)[e] == number(
            p.buf,
            count_at(p.cell, i, j, e),
        ) as int as real,
{
    if k == 2 {
        (2 + i) as nat
    } else {
        k
    }
}

/// At one point of its view, the place `p`, which holds the leaves of a record's own steps, holds
/// the number of the leaf that its key there names.
proof fn lemma_land(k: nat, p: TensorPlace, pt: Point, env: Env)
    requires
        forall|s: nat, n: nat|
            s < 5 && n < 3 && in_stage(stage_of(s).0, n) ==> #[trigger] env.contains_key(
                ValueId { step: StepId(s), node: node(n) },
            ) && env[(ValueId { step: StepId(s), node: node(n) })] == Outcome::Ok(leaf_at(s, n)),
        k < 3 && p == input_at(k, 0) && in_box(args(), pt, view_of(p).rank, view_of(p).bounds),
    ensures
        target_id(mem(k), args(), names(k), target_of(p), pt) is Some && stores_at(
            sem().codecs,
            mem(k),
            args(),
            names(k),
            view_of(p),
            target_of(p),
            env,
            pt,
        ),
{
    let m = mem(k);
    lemma_places(k, 0);
    assert(read_at(k, 0) == input_at(k, 0));
    lemma_box(args(), p, pt);
    let (i, j, e) = (pt[0], pt[1], pt[2]);
    assert(has(p, i, j, e));
    assert(pt =~= seq![i, j, e]);
    lemma_key(m, args(), p, pt);
    lemma_element(m, args(), p, i, j, e);
    lemma_scalar(k, p, pt);
    let s = lemma_leaf_number(k, p, i, j, e);
    assert(env.contains_key(ValueId { step: StepId(s), node: node(p.node) }));
}

/// The place `p`, which holds the leaves of a record's own steps, holds their values before the
/// record.
proof fn lemma_lands(k: nat, p: TensorPlace, of: spec_fn(ValueId) -> bool)
    requires
        k < 3 && p == input_at(k, 0),
    ensures
        holds_for(
            sem().codecs,
            mem(k),
            args(),
            names(k),
            stores(p),
            leaf_env(deployment(), run()),
            of,
        ),
{
    let (v, env) = (view_of(p), leaf_env(deployment(), run()));
    assert forall|s: nat, n: nat|
        s < 5 && n < 3 && in_stage(stage_of(s).0, n) implies #[trigger] env.contains_key(
        ValueId { step: StepId(s), node: node(n) },
    ) && env[ValueId { step: StepId(s), node: node(n) }] == Outcome::Ok(leaf_at(s, n)) by {
        lemma_leaf_value(s, n);
    }
    assert forall|pt: Point| #[trigger] in_box(args(), pt, v.rank, v.bounds) implies guards_defined(
        mem(k),
        args(),
        pt,
        v.guards,
    ) && target_id(mem(k), args(), names(k), target_of(p), pt) is Some && stores_at(
        sem().codecs,
        mem(k),
        args(),
        names(k),
        v,
        target_of(p),
        leaf_env(deployment(), run()),
        pt,
    ) by {
        lemma_land(k, p, pt, env);
    }
}

/// `leaf_ingress_ok` for any choice of nodes and values: each half of `ingress_ok`, the client's
/// and the engine's, is one choice.
proof fn lemma_half(on: spec_fn(GraphNodeId) -> bool, of: spec_fn(ValueId) -> bool)
    ensures
        leaf_ingress_ok(sem().codecs, deployment(), run(), on, of),
{
    let (d, r) = (deployment(), run());
    lemma_no_rewrite();
    assert forall|v: ValueId| #[trigger] leaf_env(d, r).contains_key(v) implies ok_value(
        leaf_env(d, r)[v],
    ).len() == (optimized_graph(d).lens)(v) by {
        let s = v.step.0;
        lemma_leaf_value(s, v.node.base);
    }
    assert forall|k: int, x: int|
        0 <= k < r.invocations.len() && 0 <= x < entry_of(d, r, k).len() && is_ingress_assert(
            d,
            #[trigger] entry_of(d, r, k)[x],
        ) && arrives(d, r, k, entry_of(d, r, k)[x]) implies holds_for(
        sem().codecs,
        invocation_entry(#[trigger] r.invocations[k]),
        r.invocations[k].args,
        r.invocations[k].names,
        entry_of(d, r, k)[x],
        leaf_env(d, r),
        of,
    ) by {
        lemma_unit(k as nat, 0);
        lemma_lands(k as nat, entry_at(k as nat, x as nat), of);
    }
}

/// **Every value from outside is in memory where a record's plan says that it is.**
pub proof fn lemma_arrived()
    ensures
        ingress_ok(sem().codecs, deployment(), run()),
{
    let (d, r) = (deployment(), run());
    lemma_half(|n: GraphNodeId| input_node(d, n), |v: ValueId| client_value(d, r, v));
    lemma_half(|n: GraphNodeId| true, |v: ValueId| !client_value(d, r, v));
}

} // verus!
