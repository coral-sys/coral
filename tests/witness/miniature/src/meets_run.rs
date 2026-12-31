//! `meets_run`: the attention chain (contract 6) and the fused unit (contract 7) meet their
//! contracts on the values of the concrete runs, from facts about bytes. Three cases each:
//! - request 1 (step 3), the same in both runs;
//! - request 0 (step 2) in the clean run;
//! - request 0 (step 2) in the overflow run, where attention stores a NaN, and the fused unit reads
//!   it and so faulted.
//!
//! What a run proves is in the `b1_run_*` predicates: which value each element of each buffer
//! decodes to at entry and exit, the page-table row, the body values, and that each event is
//! physically safe (`b1_events_ok`).
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::kernel_contract::*;
use crate::model::*;
use crate::layout::*;
use crate::chains::*;
use crate::meets::*;
use crate::meets_kit::*;
use crate::terms::*;
use crate::seal_t1::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Byte facts
/// Both elements of the two-element dense buffer `b` at step `s`.
#[verifier::opaque]
pub open spec fn b1_vec2_is(m: Mem, s: nat, b: BufferId, x0: Scalar, x1: Scalar) -> bool {
    b1_vec_elem_is(m, s, b, 0, x0) && b1_vec_elem_is(m, s, b, 1, x1)
}

/// Both elements of rank 0's KV page `p`.
#[verifier::opaque]
pub open spec fn b1_page2_is(m: Mem, s: nat, p: int, x0: Scalar, x1: Scalar) -> bool {
    b1_page_elem_is(m, s, p, 0, x0) && b1_page_elem_is(m, s, p, 1, x1)
}

pub open spec fn b1_fin(x: real) -> Scalar {
    Scalar::Finite(x)
}

/// A two-element dense buffer as a tensor.
pub proof fn lemma_b1_vec2_tensor(m: Mem, s: nat, b: BufferId, x: Tensor)
    requires
        b.0 < b1_nbuf(),
        x.len() == 2,
        b1_vec2_is(m, s, b, b1_fin(x[0]), b1_fin(x[1])),
    ensures
        b1_holds_vec(m, s, b1_v_vec(b, 2), x),
{
    reveal(b1_vec2_is);
    assert forall|e: int| 0 <= e < 2 implies #[trigger] b1_vec_elem_is(
        m,
        s,
        b,
        e,
        Scalar::Finite(x[e]),
    ) by {
        assert(e == 0 || e == 1);
    }
    lemma_b1_vec_tensor(m, s, b, 2, x);
}

/// A two-element dense buffer whose first element is not finite.
pub proof fn lemma_b1_vec2_nonfinite(m: Mem, s: nat, b: BufferId, x1: Scalar)
    requires
        b.0 < b1_nbuf(),
        b1_vec2_is(m, s, b, Scalar::NonFinite, x1),
    ensures
        b1_nonfinite_vec(m, s, b1_v_vec(b, 2), 0),
{
    reveal(b1_vec2_is);
    lemma_b1_vec_elem(m, s, b, 2, 0, Scalar::NonFinite);
}

// ---------------------------------------------------------------- Contract 6: what a run proves
/// The attention chain's memories: `q`, the two window pages and the page-table row at entry; `att`
/// at exit.
#[verifier::opaque]
pub open spec fn b1_run_attn(
    ev: UnitEvent,
    s: nat,
    q: (Scalar, Scalar),
    prefix: (Scalar, Scalar),
    own: (Scalar, Scalar),
    att: (Scalar, Scalar),
) -> bool {
    &&& ev.args == b1_args(s)
    &&& b1_events_ok(b1_k_attn(), ev)
    &&& b1_vec2_is(entry(ev), s, b1_b_q(0), q.0, q.1)
    &&& b1_pt_word_stored(entry(ev), 0, s, 0) && b1_pt_word_stored(entry(ev), 0, s, 1)
    &&& b1_page2_is(entry(ev), s, b1_pt_page(s, 0), prefix.0, prefix.1)
    &&& b1_page2_is(entry(ev), s, b1_pt_page(s, 1), own.0, own.1)
    &&& b1_vec2_is(exit(ev), s, b1_b_att(0), att.0, att.1)
}

/// The window from the two pages.
pub proof fn lemma_b1_run_attn_reads(
    ev: UnitEvent,
    s: nat,
    q: Tensor,
    m0: Tensor,
    m1: Tensor,
    att: (Scalar, Scalar),
)
    requires
        s == 2 || s == 3,
        q.len() == 2 && m0.len() == 2 && m1.len() == 2,
        b1_run_attn(
            ev,
            s,
            (b1_fin(q[0]), b1_fin(q[1])),
            (b1_fin(m0[0]), b1_fin(m0[1])),
            (b1_fin(m1[0]), b1_fin(m1[1])),
            att,
        ),
    ensures
        b1_attn_reads(entry(ev), s, q, seq![m0, m1]),
{
    reveal(b1_run_attn);
    reveal(b1_vec2_is);
    reveal(b1_page2_is);
    let m = entry(ev);
    assert forall|e: int| 0 <= e < 2 implies #[trigger] b1_vec_elem_is(
        m,
        s,
        b1_b_q(0),
        e,
        Scalar::Finite(q[e]),
    ) by {
        assert(e == 0 || e == 1);
    }
    assert forall|e: int| 0 <= e < 2 implies #[trigger] b1_page_elem_is(
        m,
        s,
        b1_pt_page(s, 0),
        e,
        Scalar::Finite(m0[e]),
    ) by {
        assert(e == 0 || e == 1);
    }
    assert forall|e: int| 0 <= e < 2 implies #[trigger] b1_page_elem_is(
        m,
        s,
        b1_pt_page(s, 1),
        e,
        Scalar::Finite(m1[e]),
    ) by {
        assert(e == 0 || e == 1);
    }
    lemma_b1_attn_reads_bytes(m, s, q, m0, m1);
}

/// A clean attention item whose stored output is the exact attention of its inputs.
pub proof fn lemma_b1_run_attn_clean(
    eps: real,
    ev: UnitEvent,
    s: nat,
    q: Tensor,
    m0: Tensor,
    m1: Tensor,
    t: Tensor,
)
    requires
        eps >= 0real,
        s == 2 || s == 3,
        q.len() == 2 && m0.len() == 2 && m1.len() == 2 && t.len() == 2,
        b1_run_attn(
            ev,
            s,
            (b1_fin(q[0]), b1_fin(q[1])),
            (b1_fin(m0[0]), b1_fin(m0[1])),
            (b1_fin(m1[0]), b1_fin(m1[1])),
            (b1_fin(t[0]), b1_fin(t[1])),
        ),
        ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == t,
        b1_rel(eps, b1_op_attn(), seq![seq![q], seq![m0, m1]], t),
    ensures
        meets(b1_k_attn(), b1_sem(eps), ev),
        !item_faulted(b1_codecs(), b1_k_attn(), ev, 0),
{
    // Hidden: 128,726 with it, 161,418 without (dearest of four seeds).
    hide(b1_rel);
    lemma_b1_run_attn_reads(ev, s, q, m0, m1, (b1_fin(t[0]), b1_fin(t[1])));
    reveal(b1_run_attn);
    assert(b1_b_att(0).0 < b1_nbuf());
    lemma_b1_vec2_tensor(exit(ev), s, b1_b_att(0), t);
    lemma_b1_meets_attn(eps, ev, s, q, seq![m0, m1], t);
}

/// Request 1's attention (step 3): `[9/8, 9/8]`.
pub proof fn lemma_b1_run_attn_req1(eps: real, ev: UnitEvent)
    requires
        eps >= 0real,
        b1_run_attn(
            ev,
            3,
            (b1_fin(1real / 2real), b1_fin(1real / 2real)),
            (b1_fin(1real), b1_fin(1real / 2real)),
            (b1_fin(1real / 2real), b1_fin(1real)),
            (b1_fin(9real / 8real), b1_fin(9real / 8real)),
        ),
        ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == seq![
            9real / 8real,
            9real / 8real,
        ],
    ensures
        meets(b1_k_attn(), b1_sem(eps), ev),
        !item_faulted(b1_codecs(), b1_k_attn(), ev, 0),
{
    lemma_b1_attn_values(eps);
    lemma_b1_run_attn_clean(
        eps,
        ev,
        3,
        seq![1real / 2real, 1real / 2real],
        seq![1real, 1real / 2real],
        seq![1real / 2real, 1real],
        seq![9real / 8real, 9real / 8real],
    );
}

/// Request 0's attention in the clean run (step 2): `[9/4, 9/8]`.
pub proof fn lemma_b1_run_attn_req0_clean(eps: real, ev: UnitEvent)
    requires
        eps >= 0real,
        b1_run_attn(
            ev,
            2,
            (b1_fin(1real), b1_fin(1real / 4real)),
            (b1_fin(1real), b1_fin(1real / 2real)),
            (b1_fin(1real), b1_fin(1real / 2real)),
            (b1_fin(9real / 4real), b1_fin(9real / 8real)),
        ),
        ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == seq![
            9real / 4real,
            9real / 8real,
        ],
    ensures
        meets(b1_k_attn(), b1_sem(eps), ev),
        !item_faulted(b1_codecs(), b1_k_attn(), ev, 0),
{
    lemma_b1_attn_values(eps);
    lemma_b1_run_attn_clean(
        eps,
        ev,
        2,
        seq![1real, 1real / 4real],
        seq![1real, 1real / 2real],
        seq![1real, 1real / 2real],
        seq![9real / 4real, 9real / 8real],
    );
}

/// Request 0's attention in the overflow run (step 2): `q` and the step's own page start with
/// `2^67`, and the first stored element is not finite. The body values are free.
pub proof fn lemma_b1_run_attn_req0_over(eps: real, ev: UnitEvent, x1: Scalar)
    requires
        b1_run_attn(
            ev,
            2,
            (b1_fin(147573952589676412928real), b1_fin(1real / 2real)),
            (b1_fin(1real), b1_fin(1real / 2real)),
            (b1_fin(147573952589676412928real), b1_fin(1real)),
            (Scalar::NonFinite, x1),
        ),
    ensures
        meets(b1_k_attn(), b1_sem(eps), ev),
        item_faulted(b1_codecs(), b1_k_attn(), ev, 0),
{
    reveal(b1_run_attn);
    assert(b1_b_att(0).0 < b1_nbuf());
    lemma_b1_vec2_nonfinite(exit(ev), 2, b1_b_att(0), x1);
    lemma_b1_meets_attn_fault(eps, ev, 2, 0);
}

// ---------------------------------------------------------------- Contract 7: what a run proves
/// The fused unit's memories: the token and `att` at entry; `act` at exit.
#[verifier::opaque]
pub open spec fn b1_run_fused(
    ev: UnitEvent,
    s: nat,
    tok: (Scalar, Scalar),
    att: (Scalar, Scalar),
    act: (Scalar, Scalar),
) -> bool {
    &&& ev.args == b1_args(s)
    &&& b1_events_ok(b1_k_fused(), ev)
    &&& b1_vec2_is(entry(ev), s, b1_b_tok(0), tok.0, tok.1)
    &&& b1_vec2_is(entry(ev), s, b1_b_att(0), att.0, att.1)
    &&& b1_vec2_is(exit(ev), s, b1_b_act(0), act.0, act.1)
}

/// The exact add and relu are accepted at every tolerance; the relu of a positive sum is the sum.
pub proof fn lemma_b1_fused_rel(eps: real, x: Tensor, a: Tensor, t: Tensor)
    requires
        eps >= 0real,
        x.len() == 2 && a.len() == 2 && t.len() == 2,
        t[0] == x[0] + a[0] && t[1] == x[1] + a[1],
        t[0] > 0real && t[1] > 0real,
    ensures
        b1_rel(eps, b1_op_add(), seq![seq![x], seq![a]], t),
        b1_rel(eps, b1_op_relu(), seq![seq![t]], t),
{
    reveal(b1_exact);
    reveal(b1_single_members);
    let ins = seq![seq![x], seq![a]];
    assert(b1_single_members(ins, ins[0][0].len()));
}

/// A clean fused item: the sum is positive, so `act` is the sum.
pub proof fn lemma_b1_run_fused_clean(
    eps: real,
    ev: UnitEvent,
    s: nat,
    x: Tensor,
    a: Tensor,
    t: Tensor,
)
    requires
        eps >= 0real,
        x.len() == 2 && a.len() == 2 && t.len() == 2,
        t[0] == x[0] + a[0] && t[1] == x[1] + a[1],
        t[0] > 0real && t[1] > 0real,
        b1_run_fused(
            ev,
            s,
            (b1_fin(x[0]), b1_fin(x[1])),
            (b1_fin(a[0]), b1_fin(a[1])),
            (b1_fin(t[0]), b1_fin(t[1])),
        ),
        ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == t,
        ev.body_values.contains_key((0int, 1int)) && ev.body_values[(0int, 1int)] == t,
    ensures
        meets(b1_k_fused(), b1_sem(eps), ev),
        !item_faulted(b1_codecs(), b1_k_fused(), ev, 0),
{
    lemma_b1_fused_rel(eps, x, a, t);
    reveal(b1_run_fused);
    assert(b1_b_tok(0).0 < b1_nbuf() && b1_b_att(0).0 < b1_nbuf() && b1_b_act(0).0 < b1_nbuf());
    lemma_b1_vec2_tensor(entry(ev), s, b1_b_tok(0), x);
    lemma_b1_vec2_tensor(entry(ev), s, b1_b_att(0), a);
    lemma_b1_vec2_tensor(exit(ev), s, b1_b_act(0), t);
    lemma_b1_meets_fused(eps, ev, s, x, a, t, t);
}

/// Request 1's fused unit (step 3): `[13/8, 17/8]`.
pub proof fn lemma_b1_run_fused_req1(eps: real, ev: UnitEvent)
    requires
        eps >= 0real,
        b1_run_fused(
            ev,
            3,
            (b1_fin(1real / 2real), b1_fin(1real)),
            (b1_fin(9real / 8real), b1_fin(9real / 8real)),
            (b1_fin(13real / 8real), b1_fin(17real / 8real)),
        ),
        ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == seq![
            13real / 8real,
            17real / 8real,
        ],
        ev.body_values.contains_key((0int, 1int)) && ev.body_values[(0int, 1int)] == seq![
            13real / 8real,
            17real / 8real,
        ],
    ensures
        meets(b1_k_fused(), b1_sem(eps), ev),
        !item_faulted(b1_codecs(), b1_k_fused(), ev, 0),
{
    lemma_b1_run_fused_clean(
        eps,
        ev,
        3,
        seq![1real / 2real, 1real],
        seq![9real / 8real, 9real / 8real],
        seq![13real / 8real, 17real / 8real],
    );
}

/// Request 0's fused unit in the clean run (step 2): `[13/4, 13/8]`.
pub proof fn lemma_b1_run_fused_req0_clean(eps: real, ev: UnitEvent)
    requires
        eps >= 0real,
        b1_run_fused(
            ev,
            2,
            (b1_fin(1real), b1_fin(1real / 2real)),
            (b1_fin(9real / 4real), b1_fin(9real / 8real)),
            (b1_fin(13real / 4real), b1_fin(13real / 8real)),
        ),
        ev.body_values.contains_key((0int, 0int)) && ev.body_values[(0int, 0int)] == seq![
            13real / 4real,
            13real / 8real,
        ],
        ev.body_values.contains_key((0int, 1int)) && ev.body_values[(0int, 1int)] == seq![
            13real / 4real,
            13real / 8real,
        ],
    ensures
        meets(b1_k_fused(), b1_sem(eps), ev),
        !item_faulted(b1_codecs(), b1_k_fused(), ev, 0),
{
    lemma_b1_run_fused_clean(
        eps,
        ev,
        2,
        seq![1real, 1real / 2real],
        seq![9real / 4real, 9real / 8real],
        seq![13real / 4real, 13real / 8real],
    );
}

/// Request 0's fused unit in the overflow run (step 2): it reads a non-finite `att`, so it faulted.
/// The token, `act` and the body values are free.
pub proof fn lemma_b1_run_fused_req0_over(
    eps: real,
    ev: UnitEvent,
    tok: (Scalar, Scalar),
    x1: Scalar,
    act: (Scalar, Scalar),
)
    requires
        b1_run_fused(ev, 2, tok, (Scalar::NonFinite, x1), act),
    ensures
        meets(b1_k_fused(), b1_sem(eps), ev),
        item_faulted(b1_codecs(), b1_k_fused(), ev, 0),
{
    reveal(b1_run_fused);
    assert(b1_b_att(0).0 < b1_nbuf());
    lemma_b1_vec2_nonfinite(entry(ev), 2, b1_b_att(0), x1);
    lemma_b1_meets_fused_fault(eps, ev, 2, 0);
}

} // verus!
