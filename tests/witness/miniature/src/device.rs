//! `device`: `device_ok` of the concrete runs: every unit of every record meets its contract, in
//! the clean run and in the overflow run, at every tolerance (`lemma_b1_w_device_ok`).
//!
//! One lemma per unit kind. Each reads its views' values from the run's memory image (`run_with`'s
//! byte facts), shows that the body value is the op's exact result, and calls the contract's
//! `meets` lemma (`meets_units`, and `meets_img` for the attention chain and the fused unit). In
//! the overflow run, request 0's units after the attention read a NaN.
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::run::*;
use crate::model::*;
use crate::layout::*;
use crate::plans::*;
use crate::contracts::*;
use crate::contracts_table_copy_head::*;
use crate::deployment::*;
use crate::meets::*;
use crate::meets_kit::*;
use crate::meets_run::*;
use crate::meets_img::*;
use crate::meets_units::*;
use crate::run::*;
use crate::run_vals::*;
use crate::run_with::*;
use crate::run_with_wf::*;
use crate::terms::*;
use crate::chains::*;
use crate::seal_t1::*;
#[cfg(verus_keep_ghost)]
use crate::untainted::{lemma_no_faults, no_item_faulted};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::ValueId;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Views of the image
/// What element `e` of buffer `b` decodes to at step `s`, before serial position `n`.
pub open spec fn b1_d_val(clean: bool, n: nat, b: BufferId, s: nat, e: nat) -> Scalar {
    b1_dec(
        b1_val(
            clean,
            b1_done(n >= 17, n >= 34, SlotNo(b1_slot(b, s))),
            b1_kind(b),
            b1_rank(b),
            SlotNo(b1_slot(b, s)),
            e,
        ),
    )
}

/// A dense view of the image, from its elements' values.
pub proof fn lemma_b1_d_vec(clean: bool, n: nat, b: BufferId, s: nat, len: nat, x: Tensor)
    requires
        b.0 < b1_nbuf(),
        s < b1_slots(),
        len <= 4,
        x.len() == len,
        b1_kind(b) != kind_pt() && b1_kind(b) != kind_kv() && b1_kind(b) != kind_status(),
        forall|e: nat|
            e < len ==> #[trigger] b1_d_val(clean, n, b, s, e) == Scalar::Finite(x[e as int]),
    ensures
        b1_holds_vec(b1_mem_at(clean, n), s, b1_v_vec(b, len), x),
{
    let m = b1_mem_at(clean, n);
    assert forall|e: int| 0 <= e < len implies #[trigger] b1_vec_elem_is(
        m,
        s,
        b,
        e,
        Scalar::Finite(x[e]),
    ) by {
        lemma_b1_img_dense(clean, n >= 17, n >= 34, b, s, e);
        assert(b1_d_val(clean, n, b, s, e as nat) == Scalar::Finite(x[e]));
    }
    lemma_b1_vec_tensor(m, s, b, len, x);
}

/// A dense view of the image, `len` elements, whose first element is not finite.
pub proof fn lemma_b1_d_nonfinite(clean: bool, n: nat, b: BufferId, s: nat, len: nat)
    requires
        b.0 < b1_nbuf(),
        s < b1_slots(),
        1 <= len,
        b1_kind(b) != kind_pt() && b1_kind(b) != kind_kv() && b1_kind(b) != kind_status(),
        b1_d_val(clean, n, b, s, 0) == Scalar::NonFinite,
    ensures
        b1_nonfinite_vec(b1_mem_at(clean, n), s, b1_v_vec(b, len), 0),
{
    lemma_b1_img_dense(clean, n >= 17, n >= 34, b, s, 0);
    lemma_b1_vec_elem(b1_mem_at(clean, n), s, b, len, 0, Scalar::NonFinite);
}

// ---------------------------------------------------------------- What each buffer holds
/// The token.
// verus-lint: allow(spinoff-prover-cap): rlimit 980604 -> 289436 with the spinoff; the rest of its module raises its cost, and opaque definitions and hides did not lower it
#[verifier::spinoff_prover]
pub proof fn lemma_b1_d_tok(clean: bool, n: nat, k: nat, r: nat)
    requires
        1 <= k <= 3,
        r < 2,
    ensures
        b1_holds_vec(b1_mem_at(clean, n), k, b1_v_tok(r, 2), b1_tok_real(clean, k)),
{
    reveal(b1_tok_bits);
    reveal(b1_val);
    let (b, x) = (b1_b_tok(r), b1_tok_real(clean, k));
    assert(b.0 < b1_nbuf());
    lemma_b1_dec_small();
    lemma_b1_dec_2p67();
    assert forall|e: nat| e < 2 implies #[trigger] b1_d_val(clean, n, b, k, e) == Scalar::Finite(
        x[e as int],
    ) by {
        assert(e == 0 || e == 1);
    }
    lemma_b1_d_vec(clean, n, b, k, 2, x);
}

/// The norm copies, equal to the token.
// verus-lint: allow(spinoff-prover-cap): rlimit 559974 -> 298206 with the spinoff; the rest of its module raises its cost, and opaque definitions and hides did not lower it
#[verifier::spinoff_prover]
pub proof fn lemma_b1_d_x(clean: bool, n: nat, k: nat, r: nat)
    requires
        1 <= k <= 3,
        r < 2,
    ensures
        b1_holds_vec(b1_mem_at(clean, n), k, b1_v_x(r, 2), b1_tok_real(clean, k)),
{
    reveal(b1_tok_bits);
    reveal(b1_val);
    let (b, x) = (b1_b_x(r), b1_tok_real(clean, k));
    assert(b.0 < b1_nbuf());
    lemma_b1_dec_small();
    lemma_b1_dec_2p67();
    assert forall|e: nat| e < 2 implies #[trigger] b1_d_val(clean, n, b, k, e) == Scalar::Finite(
        x[e as int],
    ) by {
        assert(e == 0 || e == 1);
    }
    lemma_b1_d_vec(clean, n, b, k, 2, x);
}

/// The norm gain.
pub proof fn lemma_b1_d_w_norm(clean: bool, n: nat, k: nat, r: nat)
    requires
        k <= 3,
        r < 2,
    ensures
        b1_holds_vec(b1_mem_at(clean, n), k, b1_v_w_norm(r, 2), b1_d_ones()),
{
    reveal(b1_val);
    let (b, x) = (b1_b_w_norm(r), seq![1real, 1real]);
    assert(b.0 < b1_nbuf());
    lemma_b1_dec_small();
    assert forall|e: nat| e < 2 implies #[trigger] b1_d_val(clean, n, b, k, e) == Scalar::Finite(
        x[e as int],
    ) by {
        assert(e == 0 || e == 1);
    }
    lemma_b1_d_vec(clean, n, b, k, 2, x);
}

/// The KV projection.
pub proof fn lemma_b1_d_w_attn(clean: bool, n: nat, k: nat)
    requires
        k <= 3,
    ensures
        b1_holds_vec(b1_mem_at(clean, n), k, b1_v_w_attn(0, 4), b1_eye2()),
{
    reveal(b1_val);
    let (b, x) = (b1_b_w_attn(0), b1_eye2());
    assert(b.0 < b1_nbuf());
    lemma_b1_dec_small();
    assert forall|e: nat| e < 4 implies #[trigger] b1_d_val(clean, n, b, k, e) == Scalar::Finite(
        x[e as int],
    ) by {
        assert(e == 0 || e == 1 || e == 2 || e == 3);
    }
    lemma_b1_d_vec(clean, n, b, k, 4, x);
}

/// The MLP weight, whole on each rank.
pub proof fn lemma_b1_d_w_mlp(clean: bool, n: nat, k: nat, r: nat)
    requires
        k <= 3,
        r < 2,
    ensures
        b1_holds_vec(b1_mem_at(clean, n), k, b1_v_w_mlp(r, 4), b1_eye2()),
{
    reveal(b1_val);
    let (b, x) = (b1_b_w_mlp(r), b1_eye2());
    assert(b.0 < b1_nbuf());
    lemma_b1_dec_small();
    assert forall|e: nat| e < 4 implies #[trigger] b1_d_val(clean, n, b, k, e) == Scalar::Finite(
        x[e as int],
    ) by {
        assert(e == 0 || e == 1 || e == 2 || e == 3);
    }
    lemma_b1_d_vec(clean, n, b, k, 4, x);
}

/// The output head.
pub proof fn lemma_b1_d_w_head(clean: bool, n: nat, k: nat)
    requires
        k <= 3,
    ensures
        b1_holds_vec(b1_mem_at(clean, n), k, b1_v_w_head(0, 4), b1_eye2()),
{
    reveal(b1_val);
    let (b, x) = (b1_b_w_head(0), b1_eye2());
    assert(b.0 < b1_nbuf());
    lemma_b1_dec_small();
    assert forall|e: nat| e < 4 implies #[trigger] b1_d_val(clean, n, b, k, e) == Scalar::Finite(
        x[e as int],
    ) by {
        assert(e == 0 || e == 1 || e == 2 || e == 3);
    }
    lemma_b1_d_vec(clean, n, b, k, 4, x);
}

/// The startup table.
pub proof fn lemma_b1_d_table(clean: bool, n: nat, k: nat)
    requires
        k <= 3,
    ensures
        b1_holds_vec(b1_mem_at(clean, n), k, b1_v_table(1, 2), b1_table_exact()),
{
    reveal(b1_val);
    let (b, x) = (b1_b_table(1), b1_table_exact());
    assert(b.0 < b1_nbuf());
    lemma_b1_dec_small();
    assert forall|e: nat| e < 2 implies #[trigger] b1_d_val(clean, n, b, k, e) == Scalar::Finite(
        x[e as int],
    ) by {
        assert(e == 0 || e == 1);
    }
    lemma_b1_d_vec(clean, n, b, k, 2, x);
}

/// The query, on both ranks.
// verus-lint: allow(spinoff-prover-cap): rlimit 752040 -> 311966 with the spinoff; the rest of its module raises its cost, and opaque definitions and hides did not lower it
#[verifier::spinoff_prover]
pub proof fn lemma_b1_d_q(clean: bool, n: nat, k: nat, r: nat)
    requires
        k == 2 || k == 3,
        r < 2,
    ensures
        b1_holds_vec(b1_mem_at(clean, n), k, b1_v_q(r, 2), b1_q_real(clean, k)),
{
    reveal(b1_q_bits);
    reveal(b1_val);
    let (b, x) = (b1_b_q(r), b1_q_real(clean, k));
    assert(b.0 < b1_nbuf());
    lemma_b1_dec_small();
    lemma_b1_dec_2p67();
    assert forall|e: nat| e < 2 implies #[trigger] b1_d_val(clean, n, b, k, e) == Scalar::Finite(
        x[e as int],
    ) by {
        assert(e == 0 || e == 1);
    }
    lemma_b1_d_vec(clean, n, b, k, 2, x);
}

/// The fused output, on both ranks.
// verus-lint: allow(spinoff-prover-cap): rlimit 895383 -> 282095 with the spinoff; the rest of its module raises its cost, and opaque definitions and hides did not lower it
#[verifier::spinoff_prover]
pub proof fn lemma_b1_d_act(clean: bool, n: nat, k: nat, r: nat)
    requires
        k == 2 || k == 3,
        !b1_faulted(clean, k),
        r < 2,
    ensures
        b1_holds_vec(b1_mem_at(clean, n), k, b1_v_act(r, 2), b1_act_real(k)),
{
    reveal(b1_act_bits);
    reveal(b1_val);
    let (b, x) = (b1_b_act(r), b1_act_real(k));
    assert(b.0 < b1_nbuf());
    lemma_b1_dec_small();
    assert forall|e: nat| e < 2 implies #[trigger] b1_d_val(clean, n, b, k, e) == Scalar::Finite(
        x[e as int],
    ) by {
        assert(e == 0 || e == 1);
    }
    lemma_b1_d_vec(clean, n, b, k, 2, x);
}

/// Rank `r`'s partial sum, before the step's AllReduce.
// verus-lint: allow(spinoff-prover-cap): rlimit 1182460 -> 386472 with the spinoff; the rest of its module raises its cost, and opaque definitions and hides did not lower it
#[verifier::spinoff_prover]
pub proof fn lemma_b1_d_part(clean: bool, n: nat, k: nat, r: nat)
    requires
        k == 2 || k == 3,
        !b1_faulted(clean, k),
        r < 2,
        n <= if k == 2 {
            16nat
        } else {
            33nat
        },
    ensures
        b1_holds_vec(b1_mem_at(clean, n), k, b1_v_ar(r, 2), b1_part_real(k, r)),
{
    reveal(b1_act_bits);
    reveal(b1_val);
    let (b, x) = (b1_b_ar(r), b1_part_real(k, r));
    assert(b.0 < b1_nbuf());
    lemma_b1_dec_small();
    assert forall|e: nat| e < 2 implies #[trigger] b1_d_val(clean, n, b, k, e) == Scalar::Finite(
        x[e as int],
    ) by {
        assert(e == 0 || e == 1);
    }
    lemma_b1_d_vec(clean, n, b, k, 2, x);
}

/// The full sum, after the step's AllReduce.
// verus-lint: allow(spinoff-prover-cap): rlimit 684828 -> 281156 with the spinoff; the rest of its module raises its cost, and opaque definitions and hides did not lower it
#[verifier::spinoff_prover]
pub proof fn lemma_b1_d_sum(clean: bool, n: nat, k: nat, r: nat)
    requires
        k == 2 || k == 3,
        !b1_faulted(clean, k),
        r < 2,
        n > if k == 2 {
            16nat
        } else {
            33nat
        },
    ensures
        b1_holds_vec(b1_mem_at(clean, n), k, b1_v_ar(r, 2), b1_act_real(k)),
{
    reveal(b1_act_bits);
    reveal(b1_val);
    let (b, x) = (b1_b_ar(r), b1_act_real(k));
    assert(b.0 < b1_nbuf());
    lemma_b1_dec_small();
    assert forall|e: nat| e < 2 implies #[trigger] b1_d_val(clean, n, b, k, e) == Scalar::Finite(
        x[e as int],
    ) by {
        assert(e == 0 || e == 1);
    }
    lemma_b1_d_vec(clean, n, b, k, 2, x);
}

/// The logits.
pub proof fn lemma_b1_d_log(clean: bool, n: nat, k: nat)
    requires
        k == 2 || k == 3,
        !b1_faulted(clean, k),
    ensures
        b1_holds_vec(b1_mem_at(clean, n), k, b1_v_log(0, 2), b1_act_real(k)),
{
    reveal(b1_act_bits);
    reveal(b1_val);
    let (b, x) = (b1_b_log(0), b1_act_real(k));
    assert(b.0 < b1_nbuf());
    lemma_b1_dec_small();
    assert forall|e: nat| e < 2 implies #[trigger] b1_d_val(clean, n, b, k, e) == Scalar::Finite(
        x[e as int],
    ) by {
        assert(e == 0 || e == 1);
    }
    lemma_b1_d_vec(clean, n, b, k, 2, x);
}

/// The next token.
pub proof fn lemma_b1_d_next(clean: bool, n: nat, k: nat)
    requires
        k == 2 || k == 3,
        !b1_faulted(clean, k),
    ensures
        b1_holds_vec(b1_mem_at(clean, n), k, b1_v_next(0, 1), b1_next_real(k)),
{
    reveal(b1_next_bits);
    reveal(b1_val);
    let (b, x) = (b1_b_next(0), b1_next_real(k));
    assert(b.0 < b1_nbuf());
    lemma_b1_dec_small();
    assert forall|e: nat| e < 1 implies #[trigger] b1_d_val(clean, n, b, k, e) == Scalar::Finite(
        x[e as int],
    ) by {
        assert(e == 0);
    }
    lemma_b1_d_vec(clean, n, b, k, 1, x);
}

/// Request 0's NaN chain in the overflow run: `act` on both ranks, the partials and the logits.
pub proof fn lemma_b1_d_nan(n: nat, r: nat)
    requires
        r < 2,
    ensures
        b1_nonfinite_vec(b1_mem_at(false, n), 2, b1_v_act(r, 2), 0),
        b1_nonfinite_vec(b1_mem_at(false, n), 2, b1_v_ar(r, 2), 0),
        b1_nonfinite_vec(b1_mem_at(false, n), 2, b1_v_log(0, 2), 0),
{
    reveal(b1_act_bits);
    reveal(b1_val);
    lemma_b1_dec_nan();
    lemma_b1_d_nonfinite(false, n, b1_b_act(r), 2, 2);
    lemma_b1_d_nonfinite(false, n, b1_b_ar(r), 2, 2);
    lemma_b1_d_nonfinite(false, n, b1_b_log(0), 2, 2);
}

/// Request 0's next token in the overflow run is not finite.
pub proof fn lemma_b1_d_nan_next(n: nat)
    ensures
        b1_nonfinite_vec(b1_mem_at(false, n), 2, b1_v_next(0, 1), 0),
{
    reveal(b1_next_bits);
    reveal(b1_val);
    lemma_b1_dec_nan();
    lemma_b1_d_nonfinite(false, n, b1_b_next(0), 2, 1);
}

// ---------------------------------------------------------------- Exact results
/// The identity matrix leaves a two-element vector unchanged.
pub proof fn lemma_b1_d_eye(eps: real, x: Tensor)
    requires
        eps >= 0real,
        x.len() == 2,
    ensures
        b1_rel(eps, b1_op_matvec(), seq![seq![x], seq![b1_eye2()]], x),
{
    reveal(b1_exact);
    let w = b1_eye2();
    lemma_b1_dot2(w.subrange(0, 2), x);
    lemma_b1_dot2(w.subrange(2, 4), x);
    let e = b1_matvec(x, w).unwrap();
    assert(e.len() == 2);
    assert(e[0] == b1_dot(w.subrange(0, 2), x));
    assert(e[1] == b1_dot(w.subrange(2, 4), x));
    assert(e =~= x);
}

/// One rank's reduction index of the identity matrix keeps that element and zeroes the other.
pub proof fn lemma_b1_d_part_rel(eps: real, k: nat, r: nat)
    requires
        eps >= 0real,
        r < 2,
    ensures
        b1_rel(
            eps,
            b1_op_mlp_part(r),
            seq![seq![b1_act_real(k)], seq![b1_eye2()]],
            b1_part_real(k, r),
        ),
{
    reveal(b1_exact);
    let (x, w, y) = (b1_act_real(k), b1_eye2(), b1_part_real(k, r));
    assert(x.len() == 2 && w.len() == 4 && y.len() == 2);
    let o = b1_matvec_part(x, w, r);
    assert(o is Some);
    let e = o.unwrap();
    assert(e.len() == 2);
    if r == 0 {
        assert(e[0] == w[0] * x[0] && e[1] == w[2] * x[0]);
    } else {
        assert(r == 1);
        assert(e[0] == w[1] * x[1] && e[1] == w[3] * x[1]);
    }
    assert(e =~= y);
}

/// The two partials add up to the full sum.
pub proof fn lemma_b1_d_sum_rel(eps: real, k: nat)
    requires
        eps >= 0real,
    ensures
        b1_rel(
            eps,
            b1_op_add(),
            seq![seq![b1_part_real(k, 0)], seq![b1_part_real(k, 1)]],
            b1_act_real(k),
        ),
{
    reveal(b1_exact);
    reveal(b1_single_members);
    let ins = seq![seq![b1_part_real(k, 0)], seq![b1_part_real(k, 1)]];
    assert(b1_single_members(ins, 2));
}

/// A gain of ones keeps the token; the table halves its second element.
pub proof fn lemma_b1_d_mul_rel(eps: real, x: Tensor)
    requires
        eps >= 0real,
        x.len() == 2,
    ensures
        b1_rel(eps, b1_op_mul(), seq![seq![x], seq![seq![1real, 1real]]], x),
        b1_rel(eps, b1_op_mul(), seq![seq![x], seq![b1_table_exact()]], seq![x[0], x[1] / 2real]),
{
    reveal(b1_exact);
    reveal(b1_single_members);
    let i1 = seq![seq![x], seq![seq![1real, 1real]]];
    let i2 = seq![seq![x], seq![b1_table_exact()]];
    assert(b1_single_members(i1, 2) && b1_single_members(i2, 2));
}

/// The index of the largest logit.
pub proof fn lemma_b1_d_argmax_rel(eps: real, k: nat)
    requires
        k == 2 || k == 3,
    ensures
        b1_rel(eps, b1_op_argmax(), seq![seq![b1_act_real(k)]], b1_next_real(k)),
{
    reveal(b1_exact);
    reveal_with_fuel(b1_argmax, 3);
    let l = b1_act_real(k);
    assert(l.drop_last().len() == 1);
    assert(seq![b1_argmax(l) as real] =~= b1_next_real(k));
}

// ---------------------------------------------------------------- Events
/// The serial position of a one-event unit.
pub open spec fn b1_d_n(k: nat, u: nat) -> nat {
    b1_sidx(k, b1_ev_index(k, u, 0))
}

/// The one event of a one-event unit is safe when its integer postcondition holds at the end.
pub proof fn lemma_b1_one_event_unit_safe(clean: bool, k: nat, u: nat, c: KernelContract)
    requires
        k < 4,
        u < b1_n_units(k),
        !(k >= 2 && u == 6),
        c == b1_unit_contract(k, u),
        ints_hold(c.events[0].int_post, b1_mem_at(clean, b1_d_n(k, u) + 1), b1_args(k)),
    ensures
        event_ok(c.events[0], b1_args(k), b1_run_event(clean, k, u, 0)),
{
    reveal(b1_run_trace_op);
    let (n, t) = (b1_d_n(k, u), b1_ev_index(k, u, 0));
    lemma_b1_sidx(k, t);
    lemma_b1_mem_step(clean, n);
    assert(b1_ev_at(k, t) == (u, 0nat));
    let se = b1_run_event(clean, k, u, 0);
    assert(b1_run_trace_op(clean, n).event == se);
    assert forall|x: Addr| #[trigger] se.stores.contains(x) implies se.m1.bytes.contains_key(x) by {
        lemma_b1_img(clean, n + 1 >= 17, n + 1 >= 34, x);
    }
}

/// A one-event unit starts and ends at the memories around its serial position, and its event is
/// safe.
pub proof fn lemma_b1_one_event_unit_memories(clean: bool, k: nat, u: nat, c: KernelContract)
    requires
        k < 4,
        u < b1_n_units(k),
        !(k >= 2 && u == 6),
        c == b1_unit_contract(k, u),
        ints_hold(c.events[0].int_post, b1_mem_at(clean, b1_d_n(k, u) + 1), b1_args(k)),
    ensures
        b1_events_ok(c, b1_run_unit_event(clean, k, u)),
        b1_run_unit_event(clean, k, u).args == b1_args(k),
        entry(b1_run_unit_event(clean, k, u)) == b1_mem_at(clean, b1_d_n(k, u)),
        exit(b1_run_unit_event(clean, k, u)) == b1_mem_at(clean, b1_d_n(k, u) + 1),
{
    let ev = b1_run_unit_event(clean, k, u);
    lemma_b1_events_len(k, u);
    lemma_b1_run_unit_event(clean, k, u);
    lemma_b1_one_event_unit_safe(clean, k, u, c);
    assert(ev.events.len() == 1 && ev.events[0] == b1_run_event(clean, k, u, 0));
    reveal(b1_events_ok);
}

/// An empty list of integer postconditions holds in any memory.
pub proof fn lemma_b1_d_no_ints(m: Mem, args: Args)
    ensures
        ints_hold(Seq::<MemAssert>::empty(), m, args),
{
}

/// The page-table row's three integer postconditions hold of the image.
pub proof fn lemma_b1_d_pt_ints(clean: bool, k: nat)
    requires
        1 <= k <= 3,
    ensures
        ints_hold(b1_k_pt().events[0].int_post, b1_mem_at(clean, b1_d_n(k, 0) + 1), b1_args(k)),
{
    let (n, args) = (b1_d_n(k, 0) + 1, b1_args(k));
    let m = b1_mem_at(clean, n);
    let post = b1_k_pt().events[0].int_post;
    lemma_b1_k_pt();
    lemma_b1_img_pt_rows(clean, n >= 17, n >= 34, k);
    lemma_b1_pt_range_stored(no_codecs(), m, IMap::empty(), IMap::empty(), 0, k);
    lemma_b1_pt_prefix_stored(no_codecs(), m, IMap::empty(), IMap::empty(), 0, k);
    lemma_b1_pt_tail_stored(no_codecs(), m, IMap::empty(), IMap::empty(), 0, k);
    assert(!(b1_pt_in_range(0) is Stores) && !(b1_pt_prefix_zero(0) is Stores) && !(
    b1_pt_tail_nonzero(0) is Stores)) by {
        reveal(b1_pt_in_range);
        reveal(b1_pt_prefix_zero);
        reveal(b1_pt_tail_nonzero);
    }
    assert forall|i: int| 0 <= i < post.len() implies !(post[i] is Stores) && holds(
        no_codecs(),
        m,
        args,
        IMap::empty(),
        #[trigger] post[i],
        IMap::empty(),
    ) by {
        assert(i == 0 || i == 1 || i == 2);
    }
}

// ---------------------------------------------------------------- One lemma per unit kind
/// The step's own KV page holds the token's bits.
proof fn lemma_b1_page_token(clean: bool, k: nat, e: int)
    requires
        1 <= k <= 3,
        0 <= e < 2,
    ensures
        b1_dec(b1_kv_bits(clean, (k - 1) as nat, e as nat)) == Scalar::Finite(
            b1_tok_real(clean, k)[e],
        ),
{
    reveal(b1_tok_bits);
    lemma_b1_dec_small();
    lemma_b1_dec_2p67();
    assert(e == 0 || e == 1);
}

/// The step's own KV page holds its token.
// verus-lint: allow(spinoff-prover-cap): rlimit 713634 -> 148220 with the spinoff; the rest of its module raises its cost, and opaque definitions and hides did not lower it
#[verifier::spinoff_prover]
pub proof fn lemma_b1_d_page(clean: bool, n: nat, k: nat)
    requires
        1 <= k <= 3,
    ensures
        forall|e: int|
            0 <= e < 2 ==> #[trigger] b1_page_elem_is(
                b1_mem_at(clean, n),
                k,
                b1_pt_page(k, b1_pos(k)),
                e,
                Scalar::Finite(b1_tok_real(clean, k)[e]),
            ),
{
    let p = (k - 1) as nat;
    assert(b1_pt_page(k, b1_pos(k)) == p);
    assert forall|e: int| 0 <= e < 2 implies #[trigger] b1_page_elem_is(
        b1_mem_at(clean, n),
        k,
        b1_pt_page(k, b1_pos(k)),
        e,
        Scalar::Finite(b1_tok_real(clean, k)[e]),
    ) by {
        lemma_b1_img_page(clean, n >= 17, n >= 34, k, p as int, e);
        lemma_b1_page_token(clean, k, e);
    }
}

/// The body value of unit `u` on item 0.
pub proof fn lemma_b1_d_body(clean: bool, k: nat, u: nat, x: Tensor)
    requires
        b1_body0(clean, k, u) == x,
    ensures
        b1_run_unit_event(clean, k, u).body_values.contains_key((0int, 0int)) && b1_run_unit_event(
            clean,
            k,
            u,
        ).body_values[(0int, 0int)] == x,
{
}

/// The lengths of the run's tensors.
pub proof fn lemma_b1_d_lens(clean: bool, k: nat)
    ensures
        b1_tok_real(clean, k).len() == 2 && b1_q_real(clean, k).len() == 2 && b1_act_real(k).len()
            == 2,
        b1_part_real(k, 0).len() == 2 && b1_part_real(k, 1).len() == 2 && b1_next_real(k).len()
            == 1,
        b1_eye2().len() == 4 && b1_table_exact().len() == 2 && b1_d_ones().len() == 2
            && b1_d_zeros().len() == 2,
{
}

pub open spec fn b1_d_ones() -> Tensor {
    seq![1real, 1real]
}

pub open spec fn b1_d_zeros() -> Tensor {
    seq![0real, 0real]
}

/// The query is the token times the table; a gain of ones keeps the token.
pub proof fn lemma_b1_d_token_rel(eps: real, clean: bool, k: nat)
    requires
        eps >= 0real,
    ensures
        b1_rel(
            eps,
            b1_op_mul(),
            seq![seq![b1_tok_real(clean, k)], seq![b1_d_ones()]],
            b1_tok_real(clean, k),
        ),
        b1_rel(
            eps,
            b1_op_mul(),
            seq![seq![b1_tok_real(clean, k)], seq![b1_table_exact()]],
            b1_q_real(clean, k),
        ),
{
    lemma_b1_d_lens(clean, k);
    lemma_b1_d_mul_rel(eps, b1_tok_real(clean, k));
}

/// The host's table is the table op's exact result.
pub proof fn lemma_b1_d_table_rel(eps: real)
    requires
        eps >= 0real,
    ensures
        b1_rel(eps, b1_op_table(), Seq::<Seq<Tensor>>::empty(), b1_table_exact()),
{
    reveal(b1_exact);
}

/// The table (load step).
pub proof fn lemma_b1_d_u_table(eps: real, clean: bool)
    requires
        eps >= 0real,
    ensures
        meets(b1_unit_contract(0, 0), b1_sem(eps), b1_run_unit_event(clean, 0, 0)),
        !item_faulted(b1_codecs(), b1_unit_contract(0, 0), b1_run_unit_event(clean, 0, 0), 0),
{
    reveal(b1_contract_of);
    reveal(b1_body0);
    let (ev, n, c) = (b1_run_unit_event(clean, 0, 0), b1_d_n(0, 0), b1_k_table());
    lemma_b1_unit_contract(0, 0);
    lemma_b1_k_table();
    lemma_b1_d_no_ints(b1_mem_at(clean, n + 1), b1_args(0));
    lemma_b1_one_event_unit_memories(clean, 0, 0, c);
    lemma_b1_d_lens(clean, 0);
    lemma_b1_d_table(clean, n + 1, 0);
    lemma_b1_d_table_rel(eps);
    lemma_b1_d_body(clean, 0, 0, b1_table_exact());
    lemma_b1_meets_table(eps, ev, 0, b1_table_exact());
}

/// A norm copy: unit 1 on rank 0, unit 2 on rank 1 (decode only).
pub proof fn lemma_b1_d_u_norm(eps: real, clean: bool, k: nat, r: nat)
    requires
        eps >= 0real,
        1 <= k <= 3,
        r < 2,
        r == 1 ==> k >= 2,
    ensures
        meets(
            b1_unit_contract(k, (1 + r) as nat),
            b1_sem(eps),
            b1_run_unit_event(clean, k, (1 + r) as nat),
        ),
        !item_faulted(
            b1_codecs(),
            b1_unit_contract(k, (1 + r) as nat),
            b1_run_unit_event(clean, k, (1 + r) as nat),
            0,
        ),
{
    reveal(b1_contract_of);
    reveal(b1_body0);
    let (ev, n, c) = (
        b1_run_unit_event(clean, k, (1 + r) as nat),
        b1_d_n(k, (1 + r) as nat),
        b1_k_norm(r),
    );
    lemma_b1_unit_contract(k, (1 + r) as nat);
    lemma_b1_k_norm(r);
    lemma_b1_d_no_ints(b1_mem_at(clean, n + 1), b1_args(k));
    lemma_b1_one_event_unit_memories(clean, k, (1 + r) as nat, c);
    lemma_b1_d_lens(clean, k);
    let x = b1_tok_real(clean, k);
    lemma_b1_d_tok(clean, n, k, r);
    lemma_b1_d_w_norm(clean, n, k, r);
    lemma_b1_d_x(clean, n + 1, k, r);
    lemma_b1_d_token_rel(eps, clean, k);
    lemma_b1_d_body(clean, k, (1 + r) as nat, x);
    lemma_b1_meets_norm(eps, ev, k, r, x, b1_d_ones(), x);
}

/// The KV write: unit 2 of the prefill, unit 3 of a decode step.
pub proof fn lemma_b1_d_u_kv(eps: real, clean: bool, k: nat, u: nat)
    requires
        eps >= 0real,
        1 <= k <= 3,
        u == if k == 1 {
            2nat
        } else {
            3nat
        },
    ensures
        meets(b1_unit_contract(k, u), b1_sem(eps), b1_run_unit_event(clean, k, u)),
        !item_faulted(b1_codecs(), b1_unit_contract(k, u), b1_run_unit_event(clean, k, u), 0),
{
    reveal(b1_contract_of);
    reveal(b1_body0);
    let (ev, n, c) = (b1_run_unit_event(clean, k, u), b1_d_n(k, u), b1_k_kv());
    lemma_b1_unit_contract(k, u);
    lemma_b1_k_kv();
    lemma_b1_d_no_ints(b1_mem_at(clean, n + 1), b1_args(k));
    lemma_b1_one_event_unit_memories(clean, k, u, c);
    lemma_b1_d_lens(clean, k);
    let x = b1_tok_real(clean, k);
    lemma_b1_d_x(clean, n, k, 0);
    lemma_b1_d_w_attn(clean, n, k);
    lemma_b1_d_eye(eps, x);
    lemma_b1_img_pt_rows(clean, n + 1 >= 17, n + 1 >= 34, k);
    lemma_b1_d_page(clean, n + 1, k);
    lemma_b1_d_body(clean, k, u, x);
    lemma_b1_meets_kv(eps, ev, k, x, b1_eye2(), x);
}

/// The query.
pub proof fn lemma_b1_d_u_q(eps: real, clean: bool, k: nat)
    requires
        eps >= 0real,
        k == 2 || k == 3,
    ensures
        meets(b1_unit_contract(k, 4), b1_sem(eps), b1_run_unit_event(clean, k, 4)),
        !item_faulted(b1_codecs(), b1_unit_contract(k, 4), b1_run_unit_event(clean, k, 4), 0),
{
    reveal(b1_contract_of);
    reveal(b1_body0);
    let (ev, n, c) = (b1_run_unit_event(clean, k, 4), b1_d_n(k, 4), b1_k_q());
    lemma_b1_unit_contract(k, 4);
    lemma_b1_k_q();
    lemma_b1_d_no_ints(b1_mem_at(clean, n + 1), b1_args(k));
    lemma_b1_one_event_unit_memories(clean, k, 4, c);
    lemma_b1_d_lens(clean, k);
    lemma_b1_d_x(clean, n, k, 1);
    lemma_b1_d_table(clean, n, k);
    lemma_b1_d_q(clean, n + 1, k, 1);
    lemma_b1_d_token_rel(eps, clean, k);
    lemma_b1_d_body(clean, k, 4, b1_q_real(clean, k));
    lemma_b1_meets_q(eps, ev, k, b1_tok_real(clean, k), b1_table_exact(), b1_q_real(clean, k));
}

/// The copy of the query to rank 0.
pub proof fn lemma_b1_d_u_copy_q(eps: real, clean: bool, k: nat)
    requires
        eps >= 0real,
        k == 2 || k == 3,
    ensures
        meets(b1_unit_contract(k, 5), b1_sem(eps), b1_run_unit_event(clean, k, 5)),
        !item_faulted(b1_codecs(), b1_unit_contract(k, 5), b1_run_unit_event(clean, k, 5), 0),
{
    reveal(b1_contract_of);
    reveal(b1_copy);
    let (ev, n, c) = (b1_run_unit_event(clean, k, 5), b1_d_n(k, 5), b1_k_copy_q());
    lemma_b1_unit_contract(k, 5);
    lemma_b1_k_copy_q();
    lemma_b1_d_no_ints(b1_mem_at(clean, n + 1), b1_args(k));
    lemma_b1_one_event_unit_memories(clean, k, 5, c);
    lemma_b1_d_lens(clean, k);
    lemma_b1_d_q(clean, n, k, 1);
    lemma_b1_d_q(clean, n + 1, k, 0);
    lemma_b1_meets_copy_q(eps, ev, k, b1_q_real(clean, k));
}

/// The copy of the fused output to rank 1.
pub proof fn lemma_b1_d_u_copy_act(eps: real, clean: bool, k: nat)
    requires
        eps >= 0real,
        k == 2 || k == 3,
        !b1_faulted(clean, k),
    ensures
        meets(b1_unit_contract(k, 8), b1_sem(eps), b1_run_unit_event(clean, k, 8)),
        !item_faulted(b1_codecs(), b1_unit_contract(k, 8), b1_run_unit_event(clean, k, 8), 0),
{
    reveal(b1_contract_of);
    reveal(b1_copy);
    let (ev, n, c) = (b1_run_unit_event(clean, k, 8), b1_d_n(k, 8), b1_k_copy_act());
    lemma_b1_unit_contract(k, 8);
    lemma_b1_k_copy_act();
    lemma_b1_d_no_ints(b1_mem_at(clean, n + 1), b1_args(k));
    lemma_b1_one_event_unit_memories(clean, k, 8, c);
    lemma_b1_d_lens(clean, k);
    lemma_b1_d_act(clean, n, k, 0);
    lemma_b1_d_act(clean, n + 1, k, 1);
    lemma_b1_meets_copy_act(eps, ev, k, b1_act_real(k));
}

/// Rank `r`'s part of the MLP.
pub proof fn lemma_b1_d_u_mlp_part(eps: real, clean: bool, k: nat, r: nat)
    requires
        eps >= 0real,
        k == 2 || k == 3,
        !b1_faulted(clean, k),
        r < 2,
    ensures
        meets(
            b1_unit_contract(k, (9 + r) as nat),
            b1_sem(eps),
            b1_run_unit_event(clean, k, (9 + r) as nat),
        ),
        !item_faulted(
            b1_codecs(),
            b1_unit_contract(k, (9 + r) as nat),
            b1_run_unit_event(clean, k, (9 + r) as nat),
            0,
        ),
{
    reveal(b1_contract_of);
    reveal(b1_body0);
    reveal(b1_sidx);
    let (ev, n, c) = (
        b1_run_unit_event(clean, k, (9 + r) as nat),
        b1_d_n(k, (9 + r) as nat),
        b1_k_mlp_part(r),
    );
    lemma_b1_unit_contract(k, (9 + r) as nat);
    lemma_b1_k_mlp_part(r);
    lemma_b1_d_no_ints(b1_mem_at(clean, n + 1), b1_args(k));
    lemma_b1_one_event_unit_memories(clean, k, (9 + r) as nat, c);
    lemma_b1_d_lens(clean, k);
    lemma_b1_d_act(clean, n, k, r);
    lemma_b1_d_w_mlp(clean, n, k, r);
    lemma_b1_d_part(clean, n + 1, k, r);
    lemma_b1_d_part_rel(eps, k, r);
    lemma_b1_d_body(clean, k, (9 + r) as nat, b1_part_real(k, r));
    lemma_b1_meets_mlp_part(eps, ev, k, r, b1_act_real(k), b1_eye2(), b1_part_real(k, r));
}

/// The AllReduce.
pub proof fn lemma_b1_d_u_allreduce(eps: real, clean: bool, k: nat)
    requires
        eps >= 0real,
        k == 2 || k == 3,
        !b1_faulted(clean, k),
    ensures
        meets(b1_unit_contract(k, 11), b1_sem(eps), b1_run_unit_event(clean, k, 11)),
        !item_faulted(b1_codecs(), b1_unit_contract(k, 11), b1_run_unit_event(clean, k, 11), 0),
{
    reveal(b1_contract_of);
    reveal(b1_body0);
    reveal(b1_sidx);
    let (ev, n, c) = (b1_run_unit_event(clean, k, 11), b1_d_n(k, 11), b1_k_allreduce());
    lemma_b1_unit_contract(k, 11);
    lemma_b1_k_allreduce();
    lemma_b1_d_no_ints(b1_mem_at(clean, n + 1), b1_args(k));
    lemma_b1_one_event_unit_memories(clean, k, 11, c);
    lemma_b1_d_lens(clean, k);
    lemma_b1_d_part(clean, n, k, 0);
    lemma_b1_d_part(clean, n, k, 1);
    lemma_b1_d_sum(clean, n + 1, k, 0);
    lemma_b1_d_sum(clean, n + 1, k, 1);
    lemma_b1_d_sum_rel(eps, k);
    lemma_b1_d_body(clean, k, 11, b1_act_real(k));
    lemma_b1_meets_allreduce(eps, ev, k, b1_part_real(k, 0), b1_part_real(k, 1), b1_act_real(k));
}

/// The logits.
pub proof fn lemma_b1_d_u_logits(eps: real, clean: bool, k: nat)
    requires
        eps >= 0real,
        k == 2 || k == 3,
        !b1_faulted(clean, k),
    ensures
        meets(b1_unit_contract(k, 12), b1_sem(eps), b1_run_unit_event(clean, k, 12)),
        !item_faulted(b1_codecs(), b1_unit_contract(k, 12), b1_run_unit_event(clean, k, 12), 0),
{
    reveal(b1_contract_of);
    reveal(b1_body0);
    reveal(b1_sidx);
    let (ev, n, c) = (b1_run_unit_event(clean, k, 12), b1_d_n(k, 12), b1_k_logits());
    lemma_b1_unit_contract(k, 12);
    lemma_b1_k_logits();
    lemma_b1_d_no_ints(b1_mem_at(clean, n + 1), b1_args(k));
    lemma_b1_one_event_unit_memories(clean, k, 12, c);
    lemma_b1_d_lens(clean, k);
    lemma_b1_d_sum(clean, n, k, 0);
    lemma_b1_d_w_head(clean, n, k);
    lemma_b1_d_log(clean, n + 1, k);
    lemma_b1_d_eye(eps, b1_act_real(k));
    lemma_b1_d_body(clean, k, 12, b1_act_real(k));
    lemma_b1_meets_logits(eps, ev, k, b1_act_real(k), b1_eye2(), b1_act_real(k));
}

/// The host copy of the next token: the same value as the GPU's.
pub proof fn lemma_b1_d_next_host(clean: bool, n: nat, k: nat)
    requires
        k == 2 || k == 3,
        !b1_faulted(clean, k),
    ensures
        b1_holds_vec(b1_mem_at(clean, n), k, b1_v_next_host(), b1_next_real(k)),
{
    reveal(b1_next_bits);
    reveal(b1_val);
    let (b, x) = (b1_b_next_host(), b1_next_real(k));
    assert(b.0 < b1_nbuf());
    lemma_b1_dec_small();
    assert forall|e: nat| e < 1 implies #[trigger] b1_d_val(clean, n, b, k, e) == Scalar::Finite(
        x[e as int],
    ) by {
        assert(e == 0);
    }
    lemma_b1_d_vec(clean, n, b, k, 1, x);
}

/// The readback of the next token to the host.
pub proof fn lemma_b1_d_u_readback(eps: real, clean: bool, k: nat)
    requires
        eps >= 0real,
        k == 2 || k == 3,
        !b1_faulted(clean, k),
    ensures
        meets(b1_unit_contract(k, 14), b1_sem(eps), b1_run_unit_event(clean, k, 14)),
        !item_faulted(b1_codecs(), b1_unit_contract(k, 14), b1_run_unit_event(clean, k, 14), 0),
{
    reveal(b1_contract_of);
    let (ev, n, c) = (b1_run_unit_event(clean, k, 14), b1_d_n(k, 14), b1_k_readback());
    lemma_b1_unit_contract(k, 14);
    lemma_b1_k_readback();
    lemma_b1_d_no_ints(b1_mem_at(clean, n + 1), b1_args(k));
    lemma_b1_one_event_unit_memories(clean, k, 14, c);
    lemma_b1_d_lens(clean, k);
    lemma_b1_d_next(clean, n, k);
    lemma_b1_d_next_host(clean, n + 1, k);
    lemma_b1_meets_readback(eps, ev, k, b1_next_real(k));
}

/// The host's read of the token, whatever it holds.
pub proof fn lemma_b1_d_u_host_read(eps: real, clean: bool, k: nat)
    requires
        k == 2 || k == 3,
    ensures
        meets(b1_unit_contract(k, 15), b1_sem(eps), b1_run_unit_event(clean, k, 15)),
        !item_faulted(b1_codecs(), b1_unit_contract(k, 15), b1_run_unit_event(clean, k, 15), 0),
{
    reveal(b1_contract_of);
    let (ev, n, c) = (b1_run_unit_event(clean, k, 15), b1_d_n(k, 15), b1_k_host_read());
    lemma_b1_unit_contract(k, 15);
    lemma_b1_k_host_read();
    lemma_b1_d_no_ints(b1_mem_at(clean, n + 1), b1_args(k));
    lemma_b1_one_event_unit_memories(clean, k, 15, c);
    lemma_b1_meets_host_read(eps, ev);
}

/// Request 0 in the overflow run: the readback reads the NaN token.
pub proof fn lemma_b1_d_u_readback_nan(eps: real)
    ensures
        meets(b1_unit_contract(2, 14), b1_sem(eps), b1_run_unit_event(false, 2, 14)),
        item_faulted(b1_codecs(), b1_unit_contract(2, 14), b1_run_unit_event(false, 2, 14), 0),
{
    reveal(b1_contract_of);
    let (ev, n, c) = (b1_run_unit_event(false, 2, 14), b1_d_n(2, 14), b1_k_readback());
    lemma_b1_unit_contract(2, 14);
    lemma_b1_k_readback();
    lemma_b1_d_no_ints(b1_mem_at(false, n + 1), b1_args(2));
    lemma_b1_one_event_unit_memories(false, 2, 14, c);
    lemma_b1_d_lens(false, 2);
    lemma_b1_d_nan_next(n);
    lemma_b1_meets_readback_nan(eps, ev, 2, seq![0real]);
}

/// The next token.
pub proof fn lemma_b1_d_u_next(eps: real, clean: bool, k: nat)
    requires
        eps >= 0real,
        k == 2 || k == 3,
        !b1_faulted(clean, k),
    ensures
        meets(b1_unit_contract(k, 13), b1_sem(eps), b1_run_unit_event(clean, k, 13)),
        !item_faulted(b1_codecs(), b1_unit_contract(k, 13), b1_run_unit_event(clean, k, 13), 0),
{
    reveal(b1_contract_of);
    reveal(b1_body0);
    let (ev, n, c) = (b1_run_unit_event(clean, k, 13), b1_d_n(k, 13), b1_k_next());
    lemma_b1_unit_contract(k, 13);
    lemma_b1_k_next();
    lemma_b1_d_no_ints(b1_mem_at(clean, n + 1), b1_args(k));
    lemma_b1_one_event_unit_memories(clean, k, 13, c);
    lemma_b1_d_lens(clean, k);
    lemma_b1_d_log(clean, n, k);
    lemma_b1_d_next(clean, n + 1, k);
    lemma_b1_d_argmax_rel(eps, k);
    lemma_b1_d_body(clean, k, 13, b1_next_real(k));
    lemma_b1_meets_next(eps, ev, k, b1_act_real(k), b1_next_real(k));
}

/// Request 0 in the overflow run: the copy reads a NaN.
pub proof fn lemma_b1_d_u_copy_act_nan(eps: real)
    ensures
        meets(b1_unit_contract(2, 8), b1_sem(eps), b1_run_unit_event(false, 2, 8)),
        item_faulted(b1_codecs(), b1_unit_contract(2, 8), b1_run_unit_event(false, 2, 8), 0),
{
    reveal(b1_contract_of);
    reveal(b1_copy);
    let (ev, n, c) = (b1_run_unit_event(false, 2, 8), b1_d_n(2, 8), b1_k_copy_act());
    lemma_b1_unit_contract(2, 8);
    lemma_b1_k_copy_act();
    lemma_b1_d_no_ints(b1_mem_at(false, n + 1), b1_args(2));
    lemma_b1_one_event_unit_memories(false, 2, 8, c);
    lemma_b1_d_lens(false, 2);
    lemma_b1_d_nan(n, 0);
    lemma_b1_meets_copy_act_nan(eps, ev, 2, b1_d_zeros(), 0);
}

/// Request 0 in the overflow run: each MLP part reads a NaN.
pub proof fn lemma_b1_d_u_mlp_part_nan(eps: real, r: nat)
    requires
        r < 2,
    ensures
        meets(
            b1_unit_contract(2, (9 + r) as nat),
            b1_sem(eps),
            b1_run_unit_event(false, 2, (9 + r) as nat),
        ),
        item_faulted(
            b1_codecs(),
            b1_unit_contract(2, (9 + r) as nat),
            b1_run_unit_event(false, 2, (9 + r) as nat),
            0,
        ),
{
    reveal(b1_contract_of);
    let (ev, n, c) = (
        b1_run_unit_event(false, 2, (9 + r) as nat),
        b1_d_n(2, (9 + r) as nat),
        b1_k_mlp_part(r),
    );
    lemma_b1_unit_contract(2, (9 + r) as nat);
    lemma_b1_k_mlp_part(r);
    lemma_b1_d_no_ints(b1_mem_at(false, n + 1), b1_args(2));
    lemma_b1_one_event_unit_memories(false, 2, (9 + r) as nat, c);
    lemma_b1_d_lens(false, 2);
    lemma_b1_d_nan(n, r);
    lemma_b1_meets_mlp_part_nan(eps, ev, 2, r, b1_d_zeros(), b1_eye2(), 0);
}

/// Request 0 in the overflow run: the AllReduce reads a NaN.
pub proof fn lemma_b1_d_u_allreduce_nan(eps: real)
    ensures
        meets(b1_unit_contract(2, 11), b1_sem(eps), b1_run_unit_event(false, 2, 11)),
        item_faulted(b1_codecs(), b1_unit_contract(2, 11), b1_run_unit_event(false, 2, 11), 0),
{
    reveal(b1_contract_of);
    let (ev, n, c) = (b1_run_unit_event(false, 2, 11), b1_d_n(2, 11), b1_k_allreduce());
    lemma_b1_unit_contract(2, 11);
    lemma_b1_k_allreduce();
    lemma_b1_d_no_ints(b1_mem_at(false, n + 1), b1_args(2));
    lemma_b1_one_event_unit_memories(false, 2, 11, c);
    lemma_b1_d_lens(false, 2);
    lemma_b1_d_nan(n, 0);
    lemma_b1_meets_allreduce_nan(eps, ev, 2, b1_d_zeros(), b1_d_zeros(), 0, 0);
}

/// Request 0 in the overflow run: the logits read a NaN.
pub proof fn lemma_b1_d_u_logits_nan(eps: real)
    ensures
        meets(b1_unit_contract(2, 12), b1_sem(eps), b1_run_unit_event(false, 2, 12)),
        item_faulted(b1_codecs(), b1_unit_contract(2, 12), b1_run_unit_event(false, 2, 12), 0),
{
    reveal(b1_contract_of);
    let (ev, n, c) = (b1_run_unit_event(false, 2, 12), b1_d_n(2, 12), b1_k_logits());
    lemma_b1_unit_contract(2, 12);
    lemma_b1_k_logits();
    lemma_b1_d_no_ints(b1_mem_at(false, n + 1), b1_args(2));
    lemma_b1_one_event_unit_memories(false, 2, 12, c);
    lemma_b1_d_lens(false, 2);
    lemma_b1_d_nan(n, 0);
    lemma_b1_meets_logits_nan(eps, ev, 2, b1_d_zeros(), b1_eye2(), 0);
}

/// Request 0 in the overflow run: the argmax reads a NaN.
pub proof fn lemma_b1_d_u_next_nan(eps: real)
    ensures
        meets(b1_unit_contract(2, 13), b1_sem(eps), b1_run_unit_event(false, 2, 13)),
        item_faulted(b1_codecs(), b1_unit_contract(2, 13), b1_run_unit_event(false, 2, 13), 0),
{
    reveal(b1_contract_of);
    let (ev, n, c) = (b1_run_unit_event(false, 2, 13), b1_d_n(2, 13), b1_k_next());
    lemma_b1_unit_contract(2, 13);
    lemma_b1_k_next();
    lemma_b1_d_no_ints(b1_mem_at(false, n + 1), b1_args(2));
    lemma_b1_one_event_unit_memories(false, 2, 13, c);
    lemma_b1_d_lens(false, 2);
    lemma_b1_d_nan(n, 0);
    lemma_b1_meets_next_nan(eps, ev, 2, b1_d_zeros(), 0);
}

/// The page-table row (unit 0 of the prefill and of both decode steps).
pub proof fn lemma_b1_d_u_pt(eps: real, clean: bool, k: nat)
    requires
        1 <= k <= 3,
    ensures
        meets(b1_unit_contract(k, 0), b1_sem(eps), b1_run_unit_event(clean, k, 0)),
        !item_faulted(b1_codecs(), b1_unit_contract(k, 0), b1_run_unit_event(clean, k, 0), 0),
{
    reveal(b1_contract_of);
    lemma_b1_unit_contract(k, 0);
    lemma_b1_d_pt_ints(clean, k);
    lemma_b1_one_event_unit_memories(clean, k, 0, b1_k_pt());
    lemma_b1_meets_pt(eps, b1_run_unit_event(clean, k, 0));
}

// ---------------------------------------------------------------- Every unit
/// The item of unit `u` of record `k` reads or writes a non-finite value: request 0 of the overflow
/// run, from the attention to the readback.
pub open spec fn b1_w_unit_faulted(clean: bool, k: nat, u: nat) -> bool {
    b1_faulted(clean, k) && 6 <= u < 15
}

/// Units 0 to 7: those that fault in neither run (0 to 5), the attention chain (6) and the fused
/// unit (7).
pub proof fn lemma_b1_w_unit_meets_lo(eps: real, clean: bool, k: nat, u: nat)
    requires
        eps >= 0real,
        k < 4,
        u < b1_n_units(k),
        u < 8,
    ensures
        meets(b1_unit_contract(k, u), b1_sem(eps), b1_run_unit_event(clean, k, u)),
        item_faulted(b1_codecs(), b1_unit_contract(k, u), b1_run_unit_event(clean, k, u), 0)
            == b1_w_unit_faulted(clean, k, u),
{
    if k == 0 {
        lemma_b1_d_u_table(eps, clean);
    } else if u == 0 {
        lemma_b1_d_u_pt(eps, clean, k);
    } else if u == 1 {
        lemma_b1_d_u_norm(eps, clean, k, 0);
    } else if k == 1 {
        lemma_b1_d_u_kv(eps, clean, k, 2);
    } else if u == 2 {
        lemma_b1_d_u_norm(eps, clean, k, 1);
    } else if u == 3 {
        lemma_b1_d_u_kv(eps, clean, k, 3);
    } else if u == 4 {
        lemma_b1_d_u_q(eps, clean, k);
    } else if u == 5 {
        lemma_b1_d_u_copy_q(eps, clean, k);
    } else if u == 6 {
        lemma_b1_w_meets_attn(eps, clean, k);
    } else {
        lemma_b1_w_meets_fused(eps, clean, k);
    }
}

/// Units 8 to 15 of a decode record.
pub proof fn lemma_b1_w_unit_meets_hi(eps: real, clean: bool, k: nat, u: nat)
    requires
        eps >= 0real,
        k == 2 || k == 3,
        8 <= u < 16,
    ensures
        meets(b1_unit_contract(k, u), b1_sem(eps), b1_run_unit_event(clean, k, u)),
        item_faulted(b1_codecs(), b1_unit_contract(k, u), b1_run_unit_event(clean, k, u), 0)
            == b1_w_unit_faulted(clean, k, u),
{
    if b1_faulted(clean, k) {
        if u == 8 {
            lemma_b1_d_u_copy_act_nan(eps);
        } else if u == 9 {
            lemma_b1_d_u_mlp_part_nan(eps, 0);
        } else if u == 10 {
            lemma_b1_d_u_mlp_part_nan(eps, 1);
        } else if u == 11 {
            lemma_b1_d_u_allreduce_nan(eps);
        } else if u == 12 {
            lemma_b1_d_u_logits_nan(eps);
        } else if u == 13 {
            lemma_b1_d_u_next_nan(eps);
        } else if u == 14 {
            lemma_b1_d_u_readback_nan(eps);
        } else {
            lemma_b1_d_u_host_read(eps, clean, k);
        }
    } else {
        if u == 8 {
            lemma_b1_d_u_copy_act(eps, clean, k);
        } else if u == 9 {
            lemma_b1_d_u_mlp_part(eps, clean, k, 0);
        } else if u == 10 {
            lemma_b1_d_u_mlp_part(eps, clean, k, 1);
        } else if u == 11 {
            lemma_b1_d_u_allreduce(eps, clean, k);
        } else if u == 12 {
            lemma_b1_d_u_logits(eps, clean, k);
        } else if u == 13 {
            lemma_b1_d_u_next(eps, clean, k);
        } else if u == 14 {
            lemma_b1_d_u_readback(eps, clean, k);
        } else {
            lemma_b1_d_u_host_read(eps, clean, k);
        }
    }
}

/// Unit `u` of record `k` meets its contract, and says whether its one item faulted.
pub proof fn lemma_b1_w_unit_meets(eps: real, clean: bool, k: nat, u: nat)
    requires
        eps >= 0real,
        k < 4,
        u < b1_n_units(k),
    ensures
        meets(b1_unit_contract(k, u), b1_sem(eps), b1_run_unit_event(clean, k, u)),
        item_faulted(b1_codecs(), b1_unit_contract(k, u), b1_run_unit_event(clean, k, u), 0)
            == b1_w_unit_faulted(clean, k, u),
{
    if u < 8 {
        lemma_b1_w_unit_meets_lo(eps, clean, k, u);
    } else {
        lemma_b1_w_unit_meets_hi(eps, clean, k, u);
    }
}

/// `kernel_units_ok`, and so `device_ok`: every unit met its contract.
pub proof fn lemma_b1_w_device_ok(eps: real, clean: bool)
    requires
        eps >= 0real,
    ensures
        kernel_units_ok(b1_sem(eps), b1_deployment(), b1_run_with(clean)),
        device_ok(b1_sem(eps), b1_deployment(), b1_run_with(clean)),
{
    lemma_b1_w_all_meet(eps, clean);
    coral_theorems::execution::run::run_miss::lemma_all_meet_units(
        b1_sem(eps),
        b1_deployment(),
        b1_run_with(clean),
    );
}

/// Every unit of the concrete run, clean or overflowing, met its contract.
pub proof fn lemma_b1_w_all_meet(eps: real, clean: bool)
    requires
        eps >= 0real,
    ensures
        ({
            let r = b1_run_with(clean);
            forall|k: int, u: int|
                0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() ==> meets(
                    contract_of(b1_deployment(), r.invocations[k].plan, u),
                    b1_sem(eps),
                    #[trigger] r.invocations[k].units[u],
                )
        }),
{
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_run_with(clean);
    assert forall|k: int, u: int|
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() implies meets(
        contract_of(d, r.invocations[k].plan, u),
        b1_sem(eps),
        #[trigger] r.invocations[k].units[u],
    ) by {
        assert(r.invocations[k] == b1_run_record(clean, k as nat));
        lemma_b1_w_unit_meets(eps, clean, k as nat, u as nat);
    }
}

/// Every contract of the deployment has one item.
proof fn lemma_b1_one_item_each(n: nat)
    ensures
        b1_contract_of(n).items == b1_one(),
{
    reveal(b1_contract_of);
    reveal(b1_k_table);
    reveal(b1_k_norm);
    reveal(b1_k_kv);
    reveal(b1_k_q);
    reveal(b1_copy);
    reveal(b1_k_copy_q);
    reveal(b1_k_attn);
    reveal(b1_k_fused);
    reveal(b1_k_copy_act);
    reveal(b1_k_mlp_part);
    reveal(b1_k_allreduce);
    reveal(b1_k_logits);
    reveal(b1_k_next);
    reveal(b1_k_pt);
    reveal(b1_k_readback);
    reveal(b1_k_host_read);
}

/// **No value of the clean run faulted.** In the overflow run request 0's did (`t1_contained`).
pub proof fn lemma_b1_w_no_fault(eps: real)
    requires
        eps >= 0real,
    ensures
        run_faults(b1_codecs(), b1_deployment(), b1_run_with(true)) == ISet::<ValueId>::empty(),
{
    let (d, r) = (b1_deployment(), b1_run_with(true));
    lemma_b1_run_with(true);
    assert forall|k: int, u: int|
        #![trigger r.invocations[k].units[u]]
        0 <= k < r.invocations.len() && 0 <= u
            < r.invocations[k].units.len() implies no_item_faulted(
        b1_codecs(),
        contract_of(d, r.invocations[k].plan, u),
        r.invocations[k].units[u],
    ) by {
        let (c, ev) = (b1_unit_contract(k as nat, u as nat), r.invocations[k].units[u]);
        assert(r.invocations[k] == b1_run_record(true, k as nat));
        lemma_b1_w_unit_meets(eps, true, k as nat, u as nat);
        lemma_b1_unit_contract(k as nat, u as nat);
        lemma_b1_one_item_each(
            if k == 0 {
                0
            } else if k == 1 {
                b1_prefill_contract(u as nat).0
            } else {
                b1_decode_contract(u as nat).0
            },
        );
        lemma_b1_one_item(entry(ev), ev.args, c);
        assert forall|i: int|
            0 <= i < item_count(entry(ev), ev.args, c) implies !#[trigger] item_faulted(
            b1_codecs(),
            c,
            ev,
            i,
        ) by {
            assert(i == 0);
        }
    }
    lemma_no_faults(b1_codecs(), d, r);
}

/// A met contract's events are physically safe.
pub proof fn lemma_b1_met_contract_event_safe(k: KernelContract, sem: Sem, ev: UnitEvent, j: int)
    requires
        meets(k, sem, ev),
        0 <= j < k.events.len(),
    ensures
        event_ok(k.events[j], ev.args, ev.events[j]),
{
}

/// Trace op `n` is physically safe: it is an event of a unit that met its contract.
pub proof fn lemma_b1_w_op_safe(clean: bool, n: nat)
    requires
        n < 38,
    ensures
        event_ok(
            b1_unit_contract(b1_srec(n), b1_run_trace_op(clean, n).unit).events[b1_run_trace_op(
                clean,
                n,
            ).local as int],
            b1_args(b1_srec(n)),
            b1_run_trace_op(clean, n).event,
        ),
{
    let (k, o) = (b1_srec(n), b1_run_trace_op(clean, n));
    lemma_b1_rw_op(clean, n);
    lemma_b1_w_unit_meets(0real, clean, k, o.unit);
    lemma_b1_met_contract_event_safe(
        b1_unit_contract(k, o.unit),
        b1_sem(0real),
        b1_run_unit_event(clean, k, o.unit),
        o.local as int,
    );
}

/// Trace op `n` finished and stayed in its event, at its record's arguments.
pub proof fn lemma_b1_w_op_ok(clean: bool, n: nat)
    requires
        n < 38,
    ensures
        op_event_ok(b1_deployment(), b1_run_with(clean), n as int),
{
    lemma_b1_run_with(clean);
    lemma_b1_rw_op(clean, n);
    lemma_b1_w_op_safe(clean, n);
}

/// Every op of the concrete run, clean or overflowing, stayed in its event, at its record's
/// arguments.
pub proof fn lemma_b1_w_in_events(clean: bool)
    ensures
        ops_in_events(b1_deployment(), b1_run_with(clean)),
{
    reveal(ops_in_events);
    let r = b1_run_with(clean);
    lemma_b1_run_with(clean);
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies #[trigger] op_event_ok(
        b1_deployment(),
        r,
        i,
    ) by {
        lemma_b1_w_op_ok(clean, i as nat);
    }
}

} // verus!
