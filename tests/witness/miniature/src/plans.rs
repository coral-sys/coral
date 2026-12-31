//! `plans`: the execution plans of the two-GPU deployment, their unit order and sync edges, and the
//! item keys every binding uses.
//!
//! Decode plan (steps 2 and 3, one request each; `before`, `after` are devices 0 and 1):
//! u0 page-table write (a kernel on r0), u1 norm copy 0 (r0), u2 norm copy 1 (r1), u3 kv (r0), u4 q
//! (r1), u5 copy q r1 -> r0, u6 attention chain (r0, two launches), u7 fused add + relu (r0), u8
//! copy act r0 -> r1, u9 mlp part 0 (r0), u10 mlp part 1 (r1), u11 joint in-place AllReduce (r0 +
//! r1), u12 logits (r0), u13 next (r0), u14 the copy of the token to the host (r0), u15 the host's
//! read of it. Prefill plan (step 1, the shared prefix): u0 page-table write (a kernel on r0), u1
//! norm copy 0 (r0), u2 kv (r0) into the prefix page. Load plan (step 0): u0 the table (a kernel on
//! r1). Weights and the table are values of the load step, read by every later step at the load key
//! `(-1, 0)`. The page-table write comes first because a step's first entry facts can only be
//! ingress facts (`runtime_ok`), so the page-table range fact the KV views need is that kernel's
//! `int_post`, not an entry fact.
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::model::eval::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use crate::terms::{lin, aff, dim};
use crate::layout::*;
use crate::model::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Unit counts
// Each unit is submitted on its own stream (stream u), so the plan's order is exactly its sync
// relation (per-stream order adds nothing): units the relation leaves unordered may overlap.
pub open spec fn b1_decode_units() -> nat {
    16
}

pub open spec fn b1_prefill_units() -> nat {
    3
}

pub open spec fn b1_load_units() -> nat {
    1
}

// ---------------------------------------------------------------- Sync edges (direct, then closed)
/// The direct order of the decode plan: `(u, v)` with `u` before `v`. Pairs absent here and from
/// the closure run unordered (the page-table write and the norms, the norm copies, kv against q and
/// its copy, the two mlp parts, the act copy against mlp part 0).
#[verifier::opaque]
pub open spec fn b1_decode_edge(u: nat, v: nat) -> bool {
    ||| (u == 0 && v == 3)
    ||| (u == 1 && v == 3)
    ||| (u == 2 && v == 4)
    ||| (u == 4 && v == 5)
    ||| (u == 3 && v == 6)
    ||| (u == 5 && v == 6)
    ||| (u == 6 && v == 7)
    ||| (u == 7 && v == 8)
    ||| (u == 7 && v == 9)
    ||| (u == 8 && v == 10)
    ||| (u == 9 && v == 11)
    ||| (u == 10 && v == 11)
    ||| (u == 11 && v == 12)
    ||| (u == 12 && v == 13)
    ||| (u == 13 && v == 14)
    ||| (u == 14 && v == 15)
}

/// The units each decode unit waits for, directly or not (the closure of `b1_decode_edge`, written
/// out).
#[verifier::opaque]
pub open spec fn b1_decode_before(u: nat, v: nat) -> bool {
    if v == 3 {
        u == 0 || u == 1
    } else if v == 4 {
        u == 2
    } else if v == 5 {
        u == 2 || u == 4
    } else if v == 6 {
        u <= 5
    } else if v == 7 {
        u <= 6
    } else if v == 8 || v == 9 {
        u <= 7
    } else if v == 10 {
        u <= 8
    } else if v == 11 {
        u <= 10
    } else if v == 12 {
        u <= 11
    } else if v == 13 {
        u <= 12
    } else if v == 14 {
        u <= 13
    } else if v == 15 {
        u <= 14
    } else {
        false
    }
}

pub open spec fn b1_decode_sync() -> ISet<(nat, nat)> {
    ISet::new(|p: (nat, nat)| b1_decode_before(p.0, p.1))
}

/// Prefill: the page-table write and norm copy 0 before kv.
pub open spec fn b1_prefill_before(u: nat, v: nat) -> bool {
    v == 2 && (u == 0 || u == 1)
}

/// The load plan has one unit (the table), so no sync edge.
pub open spec fn b1_load_sync() -> ISet<(nat, nat)> {
    ISet::empty()
}

pub open spec fn b1_prefill_sync() -> ISet<(nat, nat)> {
    ISet::new(|p: (nat, nat)| b1_prefill_before(p.0, p.1))
}

// ---------------------------------------------------------------- Item keys
/// One item per unit, named by key `(0, pos)` (layout's convention: the request's token position;
/// each step's names map it to the running step): group 0, index the position parameter.
pub open spec fn b1_item_group() -> Affine {
    aff(b1_konst(0), Seq::empty())
}

pub open spec fn b1_item_index() -> Affine {
    aff(b1_pos_lin(), Seq::empty())
}

/// The load step's one item: key `(-1, 0)` (the load key convention; every step's names map it to
/// step 0).
pub open spec fn b1_load_group() -> Affine {
    aff(b1_konst(-1), Seq::empty())
}

pub open spec fn b1_load_index() -> Affine {
    aff(b1_konst(0), Seq::empty())
}

// ---------------------------------------------------------------- Bindings
/// A binding of one item at key `(0, pos)` whose outputs are the body's values, in order.
pub open spec fn b1_bind(
    body: Seq<GraphNodeId>,
    inputs: Seq<TargetName>,
    outputs: Seq<TargetName>,
) -> Binding {
    Binding {
        body_nodes: body,
        item_group: b1_item_group(),
        item_index: b1_item_index(),
        inputs,
        outputs,
    }
}

/// Norm copy `k` (rank `k`): `n2_norm(k) = mul(tok, w_norm)`.
pub open spec fn b1_bind_norm(k: nat) -> Binding {
    b1_bind(
        seq![b1_n2_norm(k)],
        seq![b1_t_cur(b1_n_tok()), b1_t_load(b1_n_w_norm())],
        seq![b1_t_cur(b1_n2_norm(k))],
    )
}

/// `kv = matvec(norm copy 0, w_attn)` (rank 0).
pub open spec fn b1_bind_kv() -> Binding {
    b1_bind(
        seq![b1_n_kv()],
        seq![b1_t_cur(b1_n2_norm(0)), b1_t_load(b1_n_w_attn())],
        seq![b1_t_cur(b1_n_kv())],
    )
}

/// `q = mul(norm copy 1, table of the prefix step)` (rank 1).
pub open spec fn b1_bind_q() -> Binding {
    b1_bind(
        seq![b1_n_q()],
        seq![b1_t_cur(b1_n2_norm(1)), b1_t_load(b1_n_table())],
        seq![b1_t_cur(b1_n_q())],
    )
}

/// A copy of the current step's value of `node` to another device (no body; the output is the
/// port's member).
pub open spec fn b1_bind_copy(node: GraphNodeId) -> Binding {
    b1_bind(Seq::empty(), seq![b1_t_cur(node)], seq![b1_t_cur(node)])
}

/// `attn(q, kv over the window)` (rank 0, the two-launch chain).
pub open spec fn b1_bind_attn() -> Binding {
    b1_bind(
        seq![b1_n_attn()],
        seq![b1_t_cur(b1_n_q()), b1_t_window(b1_n_kv())],
        seq![b1_t_cur(b1_n_attn())],
    )
}

/// The register-fused unit: `add(tok, attn)` (unstored), then `act = relu(add)` (rank 0).
pub open spec fn b1_bind_fused() -> Binding {
    b1_bind(
        seq![b1_n_add(), b1_n_act()],
        seq![b1_t_cur(b1_n_tok()), b1_t_cur(b1_n_attn())],
        seq![b1_t_cur(b1_n_act())],
    )
}

/// mlp part `k` (rank `k`): `n2_mlp(k) = part_k(act, w_mlp)`.
pub open spec fn b1_bind_mlp_part(k: nat) -> Binding {
    b1_bind(
        seq![b1_n2_mlp(k)],
        seq![b1_t_cur(b1_n_act()), b1_t_load(b1_n_w_mlp())],
        seq![b1_t_cur(b1_n2_mlp(k))],
    )
}

/// The joint AllReduce: `mlp = add(part 0, part 1)`, stored in place on both ranks.
pub open spec fn b1_bind_allreduce() -> Binding {
    b1_bind(
        seq![b1_n_mlp()],
        seq![b1_t_cur(b1_n2_mlp(0)), b1_t_cur(b1_n2_mlp(1))],
        seq![b1_t_cur(b1_n_mlp()), b1_t_cur(b1_n_mlp())],
    )
}

/// `logits = matvec(mlp, w_head)` (rank 0).
pub open spec fn b1_bind_logits() -> Binding {
    b1_bind(
        seq![b1_n_logits()],
        seq![b1_t_cur(b1_n_mlp()), b1_t_load(b1_n_w_head())],
        seq![b1_t_cur(b1_n_logits())],
    )
}

/// `next = argmax(logits)` (rank 0).
pub open spec fn b1_bind_next() -> Binding {
    b1_bind(seq![b1_n_next()], seq![b1_t_cur(b1_n_logits())], seq![b1_t_cur(b1_n_next())])
}

/// The page-table write and the host's read of the token: no body, no ports, no outputs.
pub open spec fn b1_bind_pt() -> Binding {
    b1_bind(Seq::empty(), Seq::empty(), Seq::empty())
}

/// The table (load step only; read by every decode step at the load key `(-1, 0)`).
pub open spec fn b1_bind_table() -> Binding {
    Binding {
        body_nodes: seq![b1_n_table()],
        item_group: b1_load_group(),
        item_index: b1_load_index(),
        inputs: Seq::empty(),
        outputs: seq![b1_t_load(b1_n_table())],
    }
}

/// The decode plan's bindings, in unit order.
#[verifier::opaque]
pub open spec fn b1_decode_binding(u: nat) -> Binding {
    if u == 0 {
        b1_bind_pt()
    } else if u == 1 {
        b1_bind_norm(0)
    } else if u == 2 {
        b1_bind_norm(1)
    } else if u == 3 {
        b1_bind_kv()
    } else if u == 4 {
        b1_bind_q()
    } else if u == 5 {
        b1_bind_copy(b1_n_q())
    } else if u == 6 {
        b1_bind_attn()
    } else if u == 7 {
        b1_bind_fused()
    } else if u == 8 {
        b1_bind_copy(b1_n_act())
    } else if u == 9 {
        b1_bind_mlp_part(0)
    } else if u == 10 {
        b1_bind_mlp_part(1)
    } else if u == 11 {
        b1_bind_allreduce()
    } else if u == 12 {
        b1_bind_logits()
    } else if u == 13 {
        b1_bind_next()
    } else if u == 14 {
        b1_bind_copy(b1_n_next())
    } else {
        b1_bind_pt()
    }
}

/// The decode plan's contracts, in unit order (ContractId table in `contracts`).
pub open spec fn b1_decode_contract(u: nat) -> ContractId {
    if u == 0 {
        ContractId(14)
    } else if u == 14 {
        ContractId(15)
    } else if u == 15 {
        ContractId(16)
    } else {
        ContractId(u)
    }
}

/// The prefill plan's bindings, in unit order.
pub open spec fn b1_prefill_binding(u: nat) -> Binding {
    if u == 0 {
        b1_bind_pt()
    } else if u == 1 {
        b1_bind_norm(0)
    } else {
        b1_bind_kv()
    }
}

pub open spec fn b1_prefill_contract(u: nat) -> ContractId {
    if u == 0 {
        ContractId(14)
    } else if u == 1 {
        ContractId(1)
    } else {
        ContractId(3)
    }
}

pub open spec fn b1_decode_unit_seq() -> Seq<Unit> {
    Seq::new(
        b1_decode_units(),
        |u: int|
            Unit {
                contract: b1_decode_contract(u as nat),
                binding: b1_decode_binding(u as nat),
                stream: u as nat,
            },
    )
}

/// The load plan: the table (contract 0).
pub open spec fn b1_load_unit_seq() -> Seq<Unit> {
    seq![Unit { contract: ContractId(0), binding: b1_bind_table(), stream: 0 }]
}

pub open spec fn b1_prefill_unit_seq() -> Seq<Unit> {
    Seq::new(
        b1_prefill_units(),
        |u: int|
            Unit {
                contract: b1_prefill_contract(u as nat),
                binding: b1_prefill_binding(u as nat),
                stream: u as nat,
            },
    )
}

// ---------------------------------------------------------------- Facts
/// The decode closure contains every direct edge and is transitively closed, and every pair is
/// forward.
pub proof fn lemma_b1_decode_sync_closed()
    ensures
        forall|u: nat, v: nat| b1_decode_edge(u, v) ==> #[trigger] b1_decode_before(u, v),
        forall|u: nat, v: nat| #[trigger] b1_decode_before(u, v) ==> u < v && v < b1_decode_units(),
        forall|u: nat, v: nat, x: nat| #[trigger]
            b1_decode_before(u, v) && #[trigger] b1_decode_before(v, x) ==> b1_decode_before(u, x),
{
    reveal(b1_decode_before);
    reveal(b1_decode_edge);
}

/// The item key's affines read no point dimension past the item (binding_ok's
/// `affine_dims_below(_, 1)`).
pub proof fn lemma_b1_item_affines()
    ensures
        affine_dims_below(b1_item_group(), 1),
        affine_dims_below(b1_item_index(), 1),
{
    assert(b1_item_index().linear.terms =~= seq![(1int, Var::Param(b1_p_pos()))]);
}

} // verus!
