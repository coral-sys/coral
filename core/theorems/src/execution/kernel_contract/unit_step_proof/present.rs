//! Proof of `crate::execution::kernel_contract::lemma_members_present`: element 0 of every port
//! member is a point (positive length); there the member is stored (`stores_at` names it) or is a
//! padding zero (named by `pad_members_present`).
use crate::execution::kernel_contract::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use super::facts::*;
use vstd::prelude::*;

verus! {

/// One point of a port that stores its values and is not a zero point stores its element.
proof fn lemma_port_point(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    p: Port,
    t: TargetName,
    env: Env,
    pt: Point,
)
    requires
        port_stored(cx, m, args, names, p, t, env),
        point_ok(m, args, p.view, pt),
        !zero_at(m, args, p, pt),
    ensures
        stores_at(cx, m, args, names, p.view, t, env, pt),
{
    if p.zero.len() == 0 {
        lemma_holds_stores(cx, m, args, names, p.view, t, env, pt);
    } else {
        assert(in_box(args, pt, p.view.rank, p.view.bounds));
        assert(guards_hold(m, args, pt, p.view.guards));
    }
}

/// Member `(i, p, j)` is in `env`.
#[verifier::spinoff_prover]
proof fn lemma_member_present(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    i: int,
    p: int,
    j: int,
)
    requires
        binding_ok_opaque(w, k, b, args, names, m),
        port_stored(cx, m, args, names, k.inputs[p], b.inputs[p], env),
        pad_members_present(w, k, b, m, args, names, env),
        0 <= i < item_count(m, args, k),
        0 <= p < k.inputs.len(),
        0 <= j < member_count(m, args, k.inputs[p], i),
    ensures
        member_id(m, args, names, b.inputs[p], i, j) is Some,
        env.contains_key(member_id(m, args, names, b.inputs[p], i, j).unwrap()),
{
    let v = k.inputs[p].view;
    let t = b.inputs[p];
    lemma_bok_cov_port(w, k, b, args, names, m, i, p, j);
    let id = member_id(m, args, names, t, i, j).unwrap();
    lemma_bok_port_point(w, k, b, args, names, m, i, p, j, 0);
    let pt = choose|pt: Point| #[trigger] at_ije(m, args, v, i, j, 0, pt);
    lemma_bok_in_elem(w, k, b, args, names, m, p);
    lemma_bok_pin_in(w, k, b, args, names, m, p, pt);
    lemma_target_member(m, args, names, t, pt);
    assert(target_id(m, args, names, t, pt) == Some((id, 0int)));
    if zero_at(m, args, k.inputs[p], pt) {
        lemma_bok_zero_point(w, k, b, args, names, m, p, pt);
        assert(is_pad(w.operator_graph, w.step_graph, id.step));
        assert(member_id(m, args, names, t, i, j) == Some(id));
    } else {
        lemma_port_point(cx, m, args, names, k.inputs[p], t, env, pt);
    }
}

pub proof fn lemma_members_present_proof(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
)
    requires
        binding_ok(w, k, b, args, names, m),
        forall|p: int|
            0 <= p < k.inputs.len() ==> port_stored(
                cx,
                m,
                args,
                names,
                #[trigger] k.inputs[p],
                b.inputs[p],
                env,
            ),
        pad_members_present(w, k, b, m, args, names, env),
    ensures
        inputs_hold(cx, m, args, names, k, b, env),
{
    assert(binding_ok_opaque(w, k, b, args, names, m)) by {
        reveal(binding_ok_opaque);
    }
    assert forall|i: int, p: int, j: int|
        #![trigger member_id(m, args, names, b.inputs[p], i, j)]
        0 <= i < item_count(m, args, k) && 0 <= p < k.inputs.len() && 0 <= j < member_count(
            m,
            args,
            k.inputs[p],
            i,
        ) implies match member_id(m, args, names, b.inputs[p], i, j) {
        Some(id) => env.contains_key(id),
        None => false,
    } by {
        lemma_member_present(w, k, b, cx, m, args, names, env, i, p, j);
    }
}

} // verus!
