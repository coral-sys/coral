//! Value sources: `reaching_values_ok`'s source form for the miniature, every input port but the
//! decode attention's KV window (decode unit 6, port 1, proved by hand in `values_kv`) and every
//! `Stores` exit fact.
//!
//! Each port reads a dense `Stores` (`b1_v_vec` of one buffer, a word-free target) whose verbatim
//! source is an entry fact or an earlier unit's output (`b1_psrc`), and no unit between the source
//! and the port writes that buffer (`b1_quiet`, checked unit by unit), so by `views_any` no event
//! between writes what the port reads, at every argument the frame admits.
//! `reach_values::lemma_plain_carry` turns that into `port_src_found`; the exit facts likewise.
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use coral_spec::execution::run::*;
use crate::chains::*;
use crate::contracts::*;
use crate::contracts_table_copy_head::*;
use crate::deployment::*;
use crate::layout::*;
use crate::model::*;
use crate::plans::*;
use coral_plan_dataflow::reach_values::*;
use crate::run_with::*;
use crate::views_any::*;
pub use crate::values_late::*;
use vstd::prelude::*;

verus! {

/// The port the source form does not cover: the decode attention's KV window (two sources, proved
/// by hand).
pub open spec fn b1_is_kv_window(q: nat, u: int, p: int) -> bool {
    q == 2 && u == 6 && p == 1
}

/// The buffer port `(q, u, p)` reads.
#[verifier::opaque]
pub open spec fn b1_pbuf(q: nat, u: int, p: int) -> BufferId {
    if q == 1 && u == 1 && p == 0 {
        b1_b_tok(0)
    } else if q == 1 && u == 1 && p == 1 {
        b1_b_w_norm(0)
    } else if q == 1 && u == 2 && p == 0 {
        b1_b_x(0)
    } else if q == 1 && u == 2 && p == 1 {
        b1_b_w_attn(0)
    } else if q == 2 && u == 1 && p == 0 {
        b1_b_tok(0)
    } else if q == 2 && u == 1 && p == 1 {
        b1_b_w_norm(0)
    } else if q == 2 && u == 2 && p == 0 {
        b1_b_tok(1)
    } else if q == 2 && u == 2 && p == 1 {
        b1_b_w_norm(1)
    } else if q == 2 && u == 3 && p == 0 {
        b1_b_x(0)
    } else if q == 2 && u == 3 && p == 1 {
        b1_b_w_attn(0)
    } else if q == 2 && u == 4 && p == 0 {
        b1_b_x(1)
    } else if q == 2 && u == 4 && p == 1 {
        b1_b_table(1)
    } else if q == 2 && u == 5 && p == 0 {
        b1_b_q(1)
    } else if q == 2 && u == 6 && p == 0 {
        b1_b_q(0)
    } else if q == 2 && u == 7 && p == 0 {
        b1_b_tok(0)
    } else if q == 2 && u == 7 && p == 1 {
        b1_b_att(0)
    } else if q == 2 && u == 8 && p == 0 {
        b1_b_act(0)
    } else if q == 2 && u == 9 && p == 0 {
        b1_b_act(0)
    } else if q == 2 && u == 9 && p == 1 {
        b1_b_w_mlp(0)
    } else if q == 2 && u == 10 && p == 0 {
        b1_b_act(1)
    } else if q == 2 && u == 10 && p == 1 {
        b1_b_w_mlp(1)
    } else if q == 2 && u == 11 && p == 0 {
        b1_b_ar(0)
    } else if q == 2 && u == 11 && p == 1 {
        b1_b_ar(1)
    } else if q == 2 && u == 12 && p == 0 {
        b1_b_ar(0)
    } else if q == 2 && u == 12 && p == 1 {
        b1_b_w_head(0)
    } else if q == 2 && u == 13 && p == 0 {
        b1_b_log(0)
    } else if q == 2 && u == 14 && p == 0 {
        b1_b_next(0)
    } else {
        b1_b_tok(0)
    }
}

/// The element count port `(q, u, p)` reads.
#[verifier::opaque]
pub open spec fn b1_plen(q: nat, u: int, p: int) -> nat {
    if q == 1 && u == 1 && p == 0 {
        2
    } else if q == 1 && u == 1 && p == 1 {
        2
    } else if q == 1 && u == 2 && p == 0 {
        2
    } else if q == 1 && u == 2 && p == 1 {
        4
    } else if q == 2 && u == 1 && p == 0 {
        2
    } else if q == 2 && u == 1 && p == 1 {
        2
    } else if q == 2 && u == 2 && p == 0 {
        2
    } else if q == 2 && u == 2 && p == 1 {
        2
    } else if q == 2 && u == 3 && p == 0 {
        2
    } else if q == 2 && u == 3 && p == 1 {
        4
    } else if q == 2 && u == 4 && p == 0 {
        2
    } else if q == 2 && u == 4 && p == 1 {
        2
    } else if q == 2 && u == 5 && p == 0 {
        2
    } else if q == 2 && u == 6 && p == 0 {
        2
    } else if q == 2 && u == 7 && p == 0 {
        2
    } else if q == 2 && u == 7 && p == 1 {
        2
    } else if q == 2 && u == 8 && p == 0 {
        2
    } else if q == 2 && u == 9 && p == 0 {
        2
    } else if q == 2 && u == 9 && p == 1 {
        4
    } else if q == 2 && u == 10 && p == 0 {
        2
    } else if q == 2 && u == 10 && p == 1 {
        4
    } else if q == 2 && u == 11 && p == 0 {
        2
    } else if q == 2 && u == 11 && p == 1 {
        2
    } else if q == 2 && u == 12 && p == 0 {
        2
    } else if q == 2 && u == 12 && p == 1 {
        4
    } else if q == 2 && u == 13 && p == 0 {
        2
    } else if q == 2 && u == 14 && p == 0 {
        1
    } else {
        0
    }
}

/// The verbatim source of port `(q, u, p)`: an entry fact or output 0 of an earlier unit.
#[verifier::opaque]
pub open spec fn b1_psrc(q: nat, u: int, p: int) -> ValSrc {
    if q == 1 && u == 1 && p == 0 {
        ValSrc::Entry(0)
    } else if q == 1 && u == 1 && p == 1 {
        ValSrc::Entry(1)
    } else if q == 1 && u == 2 && p == 0 {
        ValSrc::Out(1, 0)
    } else if q == 1 && u == 2 && p == 1 {
        ValSrc::Entry(2)
    } else if q == 2 && u == 1 && p == 0 {
        ValSrc::Entry(0)
    } else if q == 2 && u == 1 && p == 1 {
        ValSrc::Entry(2)
    } else if q == 2 && u == 2 && p == 0 {
        ValSrc::Entry(1)
    } else if q == 2 && u == 2 && p == 1 {
        ValSrc::Entry(3)
    } else if q == 2 && u == 3 && p == 0 {
        ValSrc::Out(1, 0)
    } else if q == 2 && u == 3 && p == 1 {
        ValSrc::Entry(4)
    } else if q == 2 && u == 4 && p == 0 {
        ValSrc::Out(2, 0)
    } else if q == 2 && u == 4 && p == 1 {
        ValSrc::Entry(8)
    } else if q == 2 && u == 5 && p == 0 {
        ValSrc::Out(4, 0)
    } else if q == 2 && u == 6 && p == 0 {
        ValSrc::Out(5, 0)
    } else if q == 2 && u == 7 && p == 0 {
        ValSrc::Entry(0)
    } else if q == 2 && u == 7 && p == 1 {
        ValSrc::Out(6, 0)
    } else if q == 2 && u == 8 && p == 0 {
        ValSrc::Out(7, 0)
    } else if q == 2 && u == 9 && p == 0 {
        ValSrc::Out(7, 0)
    } else if q == 2 && u == 9 && p == 1 {
        ValSrc::Entry(5)
    } else if q == 2 && u == 10 && p == 0 {
        ValSrc::Out(8, 0)
    } else if q == 2 && u == 10 && p == 1 {
        ValSrc::Entry(6)
    } else if q == 2 && u == 11 && p == 0 {
        ValSrc::Out(9, 0)
    } else if q == 2 && u == 11 && p == 1 {
        ValSrc::Out(10, 0)
    } else if q == 2 && u == 12 && p == 0 {
        ValSrc::Out(11, 0)
    } else if q == 2 && u == 12 && p == 1 {
        ValSrc::Entry(7)
    } else if q == 2 && u == 13 && p == 0 {
        ValSrc::Out(12, 0)
    } else if q == 2 && u == 14 && p == 0 {
        ValSrc::Out(13, 0)
    } else {
        ValSrc::Entry(0)
    }
}

/// No unit `lo..c` of plan `q` writes buffer `bf`.
#[verifier::opaque]
pub open spec fn b1_quiet(q: nat, lo: int, c: int, bf: BufferId) -> bool {
    forall|w: int|
        #![trigger b1_unit_cid(q, w)]
        lo <= w < c ==> b1_avoid(b1_unit_cid(q, w), 0, bf) && b1_avoid(b1_unit_cid(q, w), 1, bf)
}

/// Event `j` of contract `c` avoids what events 0 and 1 avoid (`b1_wbuf_all` reads only whether `j`
/// is 0).
pub proof fn lemma_b1_avoid_j(c: nat, j: int, bf: BufferId)
    requires
        0 <= j,
        b1_avoid(c, 0, bf),
        b1_avoid(c, 1, bf),
    ensures
        b1_avoid(c, j, bf),
{
    reveal(b1_wbuf);
    if j != 0 {
        assert(b1_wbuf_all(c, j, 0) == b1_wbuf_all(c, 1, 0));
        assert(b1_wbuf_all(c, j, 1) == b1_wbuf_all(c, 1, 1));
    }
}

/// Plan 1, unit 1, port 0: no unit from 0 up to 1 writes `b1_b_tok(0)`.
pub proof fn lemma_b1_quiet_plan_1_unit_1_port_0()
    ensures
        b1_quiet(1, 0, 1, b1_b_tok(0)),
{
    reveal(b1_quiet);
    assert(b1_avoid(b1_unit_cid(1, 0), 0, b1_b_tok(0)) && b1_avoid(
        b1_unit_cid(1, 0),
        1,
        b1_b_tok(0),
    ));
    assert forall|w: int| #![trigger b1_unit_cid(1, w)] 0 <= w < 1 implies b1_avoid(
        b1_unit_cid(1, w),
        0,
        b1_b_tok(0),
    ) && b1_avoid(b1_unit_cid(1, w), 1, b1_b_tok(0)) by {
        assert(w == 0);
    }
}

/// Plan 1, unit 1, port 0: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_1_unit_1_port_0()
    requires
        1 < b1_deployment().plans[1].units.len(),
    ensures
        0 < contract_of(b1_deployment(), 1, 1).inputs.len(),
        in_stores(b1_deployment(), 1, 1, 0) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(1, 1, 0), b1_plen(1, 1, 0)),
            target: plan_unit(b1_deployment(), 1, 1).binding.inputs[0],
        }),
        contract_of(b1_deployment(), 1, 1).inputs[0].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 1, 1).binding.inputs[0]),
        val_src_ok(b1_deployment(), 1, 1, in_stores(b1_deployment(), 1, 1, 0), b1_psrc(1, 1, 0)),
        b1_pbuf(1, 1, 0).0 < b1_nbuf(),
        b1_plen(1, 1, 0) <= 4,
        b1_quiet(1, src_lo(b1_psrc(1, 1, 0)), 1, b1_pbuf(1, 1, 0)),
{
    reveal(b1_contract_of);
    reveal(b1_pbuf);
    reveal(b1_plen);
    reveal(b1_psrc);
    reveal(in_stores);
    reveal(out_stores);
    reveal(val_src_ok);
    reveal(src_lo);
    lemma_b1_prefill_unit(1);
    lemma_b1_k_norm(0);
    lemma_b1_entry_plan_1_fact_0();
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_1_unit_1_port_0();
}

/// Plan 1, unit 1, port 1: no unit from 0 up to 1 writes `b1_b_w_norm(0)`.
pub proof fn lemma_b1_quiet_plan_1_unit_1_port_1()
    ensures
        b1_quiet(1, 0, 1, b1_b_w_norm(0)),
{
    reveal(b1_quiet);
    assert(b1_avoid(b1_unit_cid(1, 0), 0, b1_b_w_norm(0)) && b1_avoid(
        b1_unit_cid(1, 0),
        1,
        b1_b_w_norm(0),
    ));
    assert forall|w: int| #![trigger b1_unit_cid(1, w)] 0 <= w < 1 implies b1_avoid(
        b1_unit_cid(1, w),
        0,
        b1_b_w_norm(0),
    ) && b1_avoid(b1_unit_cid(1, w), 1, b1_b_w_norm(0)) by {
        assert(w == 0);
    }
}

/// Plan 1, unit 1, port 1: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_1_unit_1_port_1()
    requires
        1 < b1_deployment().plans[1].units.len(),
    ensures
        1 < contract_of(b1_deployment(), 1, 1).inputs.len(),
        in_stores(b1_deployment(), 1, 1, 1) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(1, 1, 1), b1_plen(1, 1, 1)),
            target: plan_unit(b1_deployment(), 1, 1).binding.inputs[1],
        }),
        contract_of(b1_deployment(), 1, 1).inputs[1].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 1, 1).binding.inputs[1]),
        val_src_ok(b1_deployment(), 1, 1, in_stores(b1_deployment(), 1, 1, 1), b1_psrc(1, 1, 1)),
        b1_pbuf(1, 1, 1).0 < b1_nbuf(),
        b1_plen(1, 1, 1) <= 4,
        b1_quiet(1, src_lo(b1_psrc(1, 1, 1)), 1, b1_pbuf(1, 1, 1)),
{
    reveal(b1_contract_of);
    reveal(b1_pbuf);
    reveal(b1_plen);
    reveal(b1_psrc);
    reveal(in_stores);
    reveal(out_stores);
    reveal(val_src_ok);
    reveal(src_lo);
    lemma_b1_prefill_unit(1);
    lemma_b1_k_norm(0);
    lemma_b1_entry_plan_1_fact_1();
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_1_unit_1_port_1();
}

/// Plan 1, unit 1: each port's `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_1_unit_1(p: int)
    requires
        1 < b1_deployment().plans[1].units.len(),
        0 <= p < contract_of(b1_deployment(), 1, 1).inputs.len(),
        !b1_is_kv_window(1, 1, p),
    ensures
        in_stores(b1_deployment(), 1, 1, p) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(1, 1, p), b1_plen(1, 1, p)),
            target: plan_unit(b1_deployment(), 1, 1).binding.inputs[p],
        }),
        contract_of(b1_deployment(), 1, 1).inputs[p].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 1, 1).binding.inputs[p]),
        val_src_ok(b1_deployment(), 1, 1, in_stores(b1_deployment(), 1, 1, p), b1_psrc(1, 1, p)),
        b1_pbuf(1, 1, p).0 < b1_nbuf(),
        b1_plen(1, 1, p) <= 4,
        b1_quiet(1, src_lo(b1_psrc(1, 1, p)), 1, b1_pbuf(1, 1, p)),
{
    reveal(b1_contract_of);
    lemma_b1_prefill_unit(1);
    lemma_b1_k_norm(0);
    if p == 0 {
        lemma_b1_src_plan_1_unit_1_port_0();
    } else if p == 1 {
        lemma_b1_src_plan_1_unit_1_port_1();
    }
}

/// Plan 1, unit 2, port 0: no unit from 2 up to 2 writes `b1_b_x(0)`.
pub proof fn lemma_b1_quiet_plan_1_unit_2_port_0()
    ensures
        b1_quiet(1, 2, 2, b1_b_x(0)),
{
    reveal(b1_quiet);
    assert forall|w: int| #![trigger b1_unit_cid(1, w)] 2 <= w < 2 implies b1_avoid(
        b1_unit_cid(1, w),
        0,
        b1_b_x(0),
    ) && b1_avoid(b1_unit_cid(1, w), 1, b1_b_x(0)) by {
        assert(false);
    }
}

/// Plan 1, unit 2, port 0: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_1_unit_2_port_0()
    requires
        2 < b1_deployment().plans[1].units.len(),
    ensures
        0 < contract_of(b1_deployment(), 1, 2).inputs.len(),
        in_stores(b1_deployment(), 1, 2, 0) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(1, 2, 0), b1_plen(1, 2, 0)),
            target: plan_unit(b1_deployment(), 1, 2).binding.inputs[0],
        }),
        contract_of(b1_deployment(), 1, 2).inputs[0].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 1, 2).binding.inputs[0]),
        val_src_ok(b1_deployment(), 1, 2, in_stores(b1_deployment(), 1, 2, 0), b1_psrc(1, 2, 0)),
        b1_pbuf(1, 2, 0).0 < b1_nbuf(),
        b1_plen(1, 2, 0) <= 4,
        b1_quiet(1, src_lo(b1_psrc(1, 2, 0)), 2, b1_pbuf(1, 2, 0)),
{
    reveal(b1_contract_of);
    reveal(b1_pbuf);
    reveal(b1_plen);
    reveal(b1_psrc);
    reveal(in_stores);
    reveal(out_stores);
    reveal(val_src_ok);
    reveal(src_lo);
    lemma_b1_prefill_unit(2);
    lemma_b1_k_kv();
    lemma_b1_prefill_unit(1);
    lemma_b1_k_norm(0);
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_1_unit_2_port_0();
}

/// Plan 1, unit 2, port 1: no unit from 0 up to 2 writes `b1_b_w_attn(0)`.
pub proof fn lemma_b1_quiet_plan_1_unit_2_port_1()
    ensures
        b1_quiet(1, 0, 2, b1_b_w_attn(0)),
{
    reveal(b1_wbuf);
    reveal(b1_quiet);
    assert(b1_avoid(b1_unit_cid(1, 0), 0, b1_b_w_attn(0)) && b1_avoid(
        b1_unit_cid(1, 0),
        1,
        b1_b_w_attn(0),
    ));
    assert(b1_avoid(b1_unit_cid(1, 1), 0, b1_b_w_attn(0)) && b1_avoid(
        b1_unit_cid(1, 1),
        1,
        b1_b_w_attn(0),
    ));
    assert forall|w: int| #![trigger b1_unit_cid(1, w)] 0 <= w < 2 implies b1_avoid(
        b1_unit_cid(1, w),
        0,
        b1_b_w_attn(0),
    ) && b1_avoid(b1_unit_cid(1, w), 1, b1_b_w_attn(0)) by {
        assert(w == 0 || w == 1);
    }
}

/// Plan 1, unit 2, port 1: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_1_unit_2_port_1()
    requires
        2 < b1_deployment().plans[1].units.len(),
    ensures
        1 < contract_of(b1_deployment(), 1, 2).inputs.len(),
        in_stores(b1_deployment(), 1, 2, 1) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(1, 2, 1), b1_plen(1, 2, 1)),
            target: plan_unit(b1_deployment(), 1, 2).binding.inputs[1],
        }),
        contract_of(b1_deployment(), 1, 2).inputs[1].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 1, 2).binding.inputs[1]),
        val_src_ok(b1_deployment(), 1, 2, in_stores(b1_deployment(), 1, 2, 1), b1_psrc(1, 2, 1)),
        b1_pbuf(1, 2, 1).0 < b1_nbuf(),
        b1_plen(1, 2, 1) <= 4,
        b1_quiet(1, src_lo(b1_psrc(1, 2, 1)), 2, b1_pbuf(1, 2, 1)),
{
    reveal(b1_contract_of);
    reveal(b1_pbuf);
    reveal(b1_plen);
    reveal(b1_psrc);
    reveal(in_stores);
    reveal(out_stores);
    reveal(val_src_ok);
    reveal(src_lo);
    lemma_b1_prefill_unit(2);
    lemma_b1_k_kv();
    lemma_b1_entry_plan_1_fact_2();
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_1_unit_2_port_1();
}

/// Plan 1, unit 2: each port's `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_1_unit_2(p: int)
    requires
        2 < b1_deployment().plans[1].units.len(),
        0 <= p < contract_of(b1_deployment(), 1, 2).inputs.len(),
        !b1_is_kv_window(1, 2, p),
    ensures
        in_stores(b1_deployment(), 1, 2, p) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(1, 2, p), b1_plen(1, 2, p)),
            target: plan_unit(b1_deployment(), 1, 2).binding.inputs[p],
        }),
        contract_of(b1_deployment(), 1, 2).inputs[p].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 1, 2).binding.inputs[p]),
        val_src_ok(b1_deployment(), 1, 2, in_stores(b1_deployment(), 1, 2, p), b1_psrc(1, 2, p)),
        b1_pbuf(1, 2, p).0 < b1_nbuf(),
        b1_plen(1, 2, p) <= 4,
        b1_quiet(1, src_lo(b1_psrc(1, 2, p)), 2, b1_pbuf(1, 2, p)),
{
    reveal(b1_contract_of);
    lemma_b1_prefill_unit(2);
    lemma_b1_k_kv();
    if p == 0 {
        lemma_b1_src_plan_1_unit_2_port_0();
    } else if p == 1 {
        lemma_b1_src_plan_1_unit_2_port_1();
    }
}

/// Plan 2, unit 1, port 0: no unit from 0 up to 1 writes `b1_b_tok(0)`.
pub proof fn lemma_b1_quiet_plan_2_unit_1_port_0()
    ensures
        b1_quiet(2, 0, 1, b1_b_tok(0)),
{
    reveal(b1_quiet);
    assert(b1_avoid(b1_unit_cid(2, 0), 0, b1_b_tok(0)) && b1_avoid(
        b1_unit_cid(2, 0),
        1,
        b1_b_tok(0),
    ));
    assert forall|w: int| #![trigger b1_unit_cid(2, w)] 0 <= w < 1 implies b1_avoid(
        b1_unit_cid(2, w),
        0,
        b1_b_tok(0),
    ) && b1_avoid(b1_unit_cid(2, w), 1, b1_b_tok(0)) by {
        assert(w == 0);
    }
}

/// Plan 2, unit 1, port 0: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_1_port_0()
    requires
        1 < b1_deployment().plans[2].units.len(),
    ensures
        0 < contract_of(b1_deployment(), 2, 1).inputs.len(),
        in_stores(b1_deployment(), 2, 1, 0) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 1, 0), b1_plen(2, 1, 0)),
            target: plan_unit(b1_deployment(), 2, 1).binding.inputs[0],
        }),
        contract_of(b1_deployment(), 2, 1).inputs[0].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 1).binding.inputs[0]),
        val_src_ok(b1_deployment(), 2, 1, in_stores(b1_deployment(), 2, 1, 0), b1_psrc(2, 1, 0)),
        b1_pbuf(2, 1, 0).0 < b1_nbuf(),
        b1_plen(2, 1, 0) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 1, 0)), 1, b1_pbuf(2, 1, 0)),
{
    reveal(b1_contract_of);
    reveal(b1_decode_binding);
    reveal(b1_pbuf);
    reveal(b1_plen);
    reveal(b1_psrc);
    reveal(in_stores);
    reveal(out_stores);
    reveal(val_src_ok);
    reveal(src_lo);
    lemma_b1_decode_unit(1);
    lemma_b1_k_norm(0);
    lemma_b1_entry_plan_2_fact_0();
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_2_unit_1_port_0();
}

/// Plan 2, unit 1, port 1: no unit from 0 up to 1 writes `b1_b_w_norm(0)`.
pub proof fn lemma_b1_quiet_plan_2_unit_1_port_1()
    ensures
        b1_quiet(2, 0, 1, b1_b_w_norm(0)),
{
    reveal(b1_quiet);
    assert(b1_avoid(b1_unit_cid(2, 0), 0, b1_b_w_norm(0)) && b1_avoid(
        b1_unit_cid(2, 0),
        1,
        b1_b_w_norm(0),
    ));
    assert forall|w: int| #![trigger b1_unit_cid(2, w)] 0 <= w < 1 implies b1_avoid(
        b1_unit_cid(2, w),
        0,
        b1_b_w_norm(0),
    ) && b1_avoid(b1_unit_cid(2, w), 1, b1_b_w_norm(0)) by {
        assert(w == 0);
    }
}

/// Plan 2, unit 1, port 1: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_1_port_1()
    requires
        1 < b1_deployment().plans[2].units.len(),
    ensures
        1 < contract_of(b1_deployment(), 2, 1).inputs.len(),
        in_stores(b1_deployment(), 2, 1, 1) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 1, 1), b1_plen(2, 1, 1)),
            target: plan_unit(b1_deployment(), 2, 1).binding.inputs[1],
        }),
        contract_of(b1_deployment(), 2, 1).inputs[1].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 1).binding.inputs[1]),
        val_src_ok(b1_deployment(), 2, 1, in_stores(b1_deployment(), 2, 1, 1), b1_psrc(2, 1, 1)),
        b1_pbuf(2, 1, 1).0 < b1_nbuf(),
        b1_plen(2, 1, 1) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 1, 1)), 1, b1_pbuf(2, 1, 1)),
{
    reveal(b1_contract_of);
    reveal(b1_decode_binding);
    reveal(b1_pbuf);
    reveal(b1_plen);
    reveal(b1_psrc);
    reveal(in_stores);
    reveal(out_stores);
    reveal(val_src_ok);
    reveal(src_lo);
    lemma_b1_decode_unit(1);
    lemma_b1_k_norm(0);
    lemma_b1_entry_plan_2_fact_2();
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_2_unit_1_port_1();
}

/// Plan 2, unit 1: each port's `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_1(p: int)
    requires
        1 < b1_deployment().plans[2].units.len(),
        0 <= p < contract_of(b1_deployment(), 2, 1).inputs.len(),
        !b1_is_kv_window(2, 1, p),
    ensures
        in_stores(b1_deployment(), 2, 1, p) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 1, p), b1_plen(2, 1, p)),
            target: plan_unit(b1_deployment(), 2, 1).binding.inputs[p],
        }),
        contract_of(b1_deployment(), 2, 1).inputs[p].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 1).binding.inputs[p]),
        val_src_ok(b1_deployment(), 2, 1, in_stores(b1_deployment(), 2, 1, p), b1_psrc(2, 1, p)),
        b1_pbuf(2, 1, p).0 < b1_nbuf(),
        b1_plen(2, 1, p) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 1, p)), 1, b1_pbuf(2, 1, p)),
{
    reveal(b1_contract_of);
    lemma_b1_decode_unit(1);
    lemma_b1_k_norm(0);
    if p == 0 {
        lemma_b1_src_plan_2_unit_1_port_0();
    } else if p == 1 {
        lemma_b1_src_plan_2_unit_1_port_1();
    }
}

/// Plan 2, unit 2, port 0: no unit from 0 up to 2 writes `b1_b_tok(1)`.
pub proof fn lemma_b1_quiet_plan_2_unit_2_port_0()
    ensures
        b1_quiet(2, 0, 2, b1_b_tok(1)),
{
    reveal(b1_wbuf);
    reveal(b1_quiet);
    assert(b1_avoid(b1_unit_cid(2, 0), 0, b1_b_tok(1)) && b1_avoid(
        b1_unit_cid(2, 0),
        1,
        b1_b_tok(1),
    ));
    assert(b1_avoid(b1_unit_cid(2, 1), 0, b1_b_tok(1)) && b1_avoid(
        b1_unit_cid(2, 1),
        1,
        b1_b_tok(1),
    ));
    assert forall|w: int| #![trigger b1_unit_cid(2, w)] 0 <= w < 2 implies b1_avoid(
        b1_unit_cid(2, w),
        0,
        b1_b_tok(1),
    ) && b1_avoid(b1_unit_cid(2, w), 1, b1_b_tok(1)) by {
        assert(w == 0 || w == 1);
    }
}

/// Plan 2, unit 2, port 0: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_2_port_0()
    requires
        2 < b1_deployment().plans[2].units.len(),
    ensures
        0 < contract_of(b1_deployment(), 2, 2).inputs.len(),
        in_stores(b1_deployment(), 2, 2, 0) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 2, 0), b1_plen(2, 2, 0)),
            target: plan_unit(b1_deployment(), 2, 2).binding.inputs[0],
        }),
        contract_of(b1_deployment(), 2, 2).inputs[0].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 2).binding.inputs[0]),
        val_src_ok(b1_deployment(), 2, 2, in_stores(b1_deployment(), 2, 2, 0), b1_psrc(2, 2, 0)),
        b1_pbuf(2, 2, 0).0 < b1_nbuf(),
        b1_plen(2, 2, 0) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 2, 0)), 2, b1_pbuf(2, 2, 0)),
{
    reveal(b1_contract_of);
    reveal(b1_decode_binding);
    reveal(b1_pbuf);
    reveal(b1_plen);
    reveal(b1_psrc);
    reveal(in_stores);
    reveal(out_stores);
    reveal(val_src_ok);
    reveal(src_lo);
    lemma_b1_decode_unit(2);
    lemma_b1_k_norm(1);
    lemma_b1_entry_plan_2_fact_1();
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_2_unit_2_port_0();
}

/// Plan 2, unit 2, port 1: no unit from 0 up to 2 writes `b1_b_w_norm(1)`.
pub proof fn lemma_b1_quiet_plan_2_unit_2_port_1()
    ensures
        b1_quiet(2, 0, 2, b1_b_w_norm(1)),
{
    reveal(b1_wbuf);
    reveal(b1_quiet);
    assert(b1_avoid(b1_unit_cid(2, 0), 0, b1_b_w_norm(1)) && b1_avoid(
        b1_unit_cid(2, 0),
        1,
        b1_b_w_norm(1),
    ));
    assert(b1_avoid(b1_unit_cid(2, 1), 0, b1_b_w_norm(1)) && b1_avoid(
        b1_unit_cid(2, 1),
        1,
        b1_b_w_norm(1),
    ));
    assert forall|w: int| #![trigger b1_unit_cid(2, w)] 0 <= w < 2 implies b1_avoid(
        b1_unit_cid(2, w),
        0,
        b1_b_w_norm(1),
    ) && b1_avoid(b1_unit_cid(2, w), 1, b1_b_w_norm(1)) by {
        assert(w == 0 || w == 1);
    }
}

/// Plan 2, unit 2, port 1: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_2_port_1()
    requires
        2 < b1_deployment().plans[2].units.len(),
    ensures
        1 < contract_of(b1_deployment(), 2, 2).inputs.len(),
        in_stores(b1_deployment(), 2, 2, 1) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 2, 1), b1_plen(2, 2, 1)),
            target: plan_unit(b1_deployment(), 2, 2).binding.inputs[1],
        }),
        contract_of(b1_deployment(), 2, 2).inputs[1].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 2).binding.inputs[1]),
        val_src_ok(b1_deployment(), 2, 2, in_stores(b1_deployment(), 2, 2, 1), b1_psrc(2, 2, 1)),
        b1_pbuf(2, 2, 1).0 < b1_nbuf(),
        b1_plen(2, 2, 1) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 2, 1)), 2, b1_pbuf(2, 2, 1)),
{
    reveal(b1_contract_of);
    reveal(b1_decode_binding);
    reveal(b1_pbuf);
    reveal(b1_plen);
    reveal(b1_psrc);
    reveal(in_stores);
    reveal(out_stores);
    reveal(val_src_ok);
    reveal(src_lo);
    lemma_b1_decode_unit(2);
    lemma_b1_k_norm(1);
    lemma_b1_entry_plan_2_fact_3();
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_2_unit_2_port_1();
}

/// Plan 2, unit 2: each port's `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_2(p: int)
    requires
        2 < b1_deployment().plans[2].units.len(),
        0 <= p < contract_of(b1_deployment(), 2, 2).inputs.len(),
        !b1_is_kv_window(2, 2, p),
    ensures
        in_stores(b1_deployment(), 2, 2, p) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 2, p), b1_plen(2, 2, p)),
            target: plan_unit(b1_deployment(), 2, 2).binding.inputs[p],
        }),
        contract_of(b1_deployment(), 2, 2).inputs[p].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 2).binding.inputs[p]),
        val_src_ok(b1_deployment(), 2, 2, in_stores(b1_deployment(), 2, 2, p), b1_psrc(2, 2, p)),
        b1_pbuf(2, 2, p).0 < b1_nbuf(),
        b1_plen(2, 2, p) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 2, p)), 2, b1_pbuf(2, 2, p)),
{
    reveal(b1_contract_of);
    lemma_b1_decode_unit(2);
    lemma_b1_k_norm(1);
    if p == 0 {
        lemma_b1_src_plan_2_unit_2_port_0();
    } else if p == 1 {
        lemma_b1_src_plan_2_unit_2_port_1();
    }
}

/// Plan 2, unit 3, port 0: no unit from 2 up to 3 writes `b1_b_x(0)`.
pub proof fn lemma_b1_quiet_plan_2_unit_3_port_0()
    ensures
        b1_quiet(2, 2, 3, b1_b_x(0)),
{
    reveal(b1_wbuf);
    reveal(b1_quiet);
    assert(b1_avoid(b1_unit_cid(2, 2), 0, b1_b_x(0)) && b1_avoid(b1_unit_cid(2, 2), 1, b1_b_x(0)));
    assert forall|w: int| #![trigger b1_unit_cid(2, w)] 2 <= w < 3 implies b1_avoid(
        b1_unit_cid(2, w),
        0,
        b1_b_x(0),
    ) && b1_avoid(b1_unit_cid(2, w), 1, b1_b_x(0)) by {
        assert(w == 2);
    }
}

/// Plan 2, unit 3, port 0: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_3_port_0()
    requires
        3 < b1_deployment().plans[2].units.len(),
    ensures
        0 < contract_of(b1_deployment(), 2, 3).inputs.len(),
        in_stores(b1_deployment(), 2, 3, 0) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 3, 0), b1_plen(2, 3, 0)),
            target: plan_unit(b1_deployment(), 2, 3).binding.inputs[0],
        }),
        contract_of(b1_deployment(), 2, 3).inputs[0].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 3).binding.inputs[0]),
        val_src_ok(b1_deployment(), 2, 3, in_stores(b1_deployment(), 2, 3, 0), b1_psrc(2, 3, 0)),
        b1_pbuf(2, 3, 0).0 < b1_nbuf(),
        b1_plen(2, 3, 0) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 3, 0)), 3, b1_pbuf(2, 3, 0)),
{
    reveal(b1_contract_of);
    reveal(b1_decode_binding);
    reveal(b1_pbuf);
    reveal(b1_plen);
    reveal(b1_psrc);
    reveal(in_stores);
    reveal(out_stores);
    reveal(val_src_ok);
    reveal(src_lo);
    lemma_b1_decode_unit(3);
    lemma_b1_k_kv();
    lemma_b1_decode_unit(1);
    lemma_b1_k_norm(0);
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_2_unit_3_port_0();
}

/// Plan 2, unit 3, port 1: no unit from 0 up to 3 writes `b1_b_w_attn(0)`.
pub proof fn lemma_b1_quiet_plan_2_unit_3_port_1()
    ensures
        b1_quiet(2, 0, 3, b1_b_w_attn(0)),
{
    reveal(b1_wbuf);
    reveal(b1_quiet);
    assert(b1_avoid(b1_unit_cid(2, 0), 0, b1_b_w_attn(0)) && b1_avoid(
        b1_unit_cid(2, 0),
        1,
        b1_b_w_attn(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 1), 0, b1_b_w_attn(0)) && b1_avoid(
        b1_unit_cid(2, 1),
        1,
        b1_b_w_attn(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 2), 0, b1_b_w_attn(0)) && b1_avoid(
        b1_unit_cid(2, 2),
        1,
        b1_b_w_attn(0),
    ));
    assert forall|w: int| #![trigger b1_unit_cid(2, w)] 0 <= w < 3 implies b1_avoid(
        b1_unit_cid(2, w),
        0,
        b1_b_w_attn(0),
    ) && b1_avoid(b1_unit_cid(2, w), 1, b1_b_w_attn(0)) by {
        assert(w == 0 || w == 1 || w == 2);
    }
}

/// Plan 2, unit 3, port 1: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_3_port_1()
    requires
        3 < b1_deployment().plans[2].units.len(),
    ensures
        1 < contract_of(b1_deployment(), 2, 3).inputs.len(),
        in_stores(b1_deployment(), 2, 3, 1) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 3, 1), b1_plen(2, 3, 1)),
            target: plan_unit(b1_deployment(), 2, 3).binding.inputs[1],
        }),
        contract_of(b1_deployment(), 2, 3).inputs[1].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 3).binding.inputs[1]),
        val_src_ok(b1_deployment(), 2, 3, in_stores(b1_deployment(), 2, 3, 1), b1_psrc(2, 3, 1)),
        b1_pbuf(2, 3, 1).0 < b1_nbuf(),
        b1_plen(2, 3, 1) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 3, 1)), 3, b1_pbuf(2, 3, 1)),
{
    reveal(b1_contract_of);
    reveal(b1_decode_binding);
    reveal(b1_pbuf);
    reveal(b1_plen);
    reveal(b1_psrc);
    reveal(in_stores);
    reveal(out_stores);
    reveal(val_src_ok);
    reveal(src_lo);
    lemma_b1_decode_unit(3);
    lemma_b1_k_kv();
    lemma_b1_entry_plan_2_fact_4();
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_2_unit_3_port_1();
}

/// Plan 2, unit 3: each port's `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_3(p: int)
    requires
        3 < b1_deployment().plans[2].units.len(),
        0 <= p < contract_of(b1_deployment(), 2, 3).inputs.len(),
        !b1_is_kv_window(2, 3, p),
    ensures
        in_stores(b1_deployment(), 2, 3, p) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 3, p), b1_plen(2, 3, p)),
            target: plan_unit(b1_deployment(), 2, 3).binding.inputs[p],
        }),
        contract_of(b1_deployment(), 2, 3).inputs[p].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 3).binding.inputs[p]),
        val_src_ok(b1_deployment(), 2, 3, in_stores(b1_deployment(), 2, 3, p), b1_psrc(2, 3, p)),
        b1_pbuf(2, 3, p).0 < b1_nbuf(),
        b1_plen(2, 3, p) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 3, p)), 3, b1_pbuf(2, 3, p)),
{
    reveal(b1_contract_of);
    lemma_b1_decode_unit(3);
    lemma_b1_k_kv();
    if p == 0 {
        lemma_b1_src_plan_2_unit_3_port_0();
    } else if p == 1 {
        lemma_b1_src_plan_2_unit_3_port_1();
    }
}

/// Plan 2, unit 4, port 0: no unit from 3 up to 4 writes `b1_b_x(1)`.
pub proof fn lemma_b1_quiet_plan_2_unit_4_port_0()
    ensures
        b1_quiet(2, 3, 4, b1_b_x(1)),
{
    reveal(b1_wbuf);
    reveal(b1_quiet);
    assert(b1_avoid(b1_unit_cid(2, 3), 0, b1_b_x(1)) && b1_avoid(b1_unit_cid(2, 3), 1, b1_b_x(1)));
    assert forall|w: int| #![trigger b1_unit_cid(2, w)] 3 <= w < 4 implies b1_avoid(
        b1_unit_cid(2, w),
        0,
        b1_b_x(1),
    ) && b1_avoid(b1_unit_cid(2, w), 1, b1_b_x(1)) by {
        assert(w == 3);
    }
}

/// Plan 2, unit 4, port 0: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_4_port_0()
    requires
        4 < b1_deployment().plans[2].units.len(),
    ensures
        0 < contract_of(b1_deployment(), 2, 4).inputs.len(),
        in_stores(b1_deployment(), 2, 4, 0) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 4, 0), b1_plen(2, 4, 0)),
            target: plan_unit(b1_deployment(), 2, 4).binding.inputs[0],
        }),
        contract_of(b1_deployment(), 2, 4).inputs[0].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 4).binding.inputs[0]),
        val_src_ok(b1_deployment(), 2, 4, in_stores(b1_deployment(), 2, 4, 0), b1_psrc(2, 4, 0)),
        b1_pbuf(2, 4, 0).0 < b1_nbuf(),
        b1_plen(2, 4, 0) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 4, 0)), 4, b1_pbuf(2, 4, 0)),
{
    reveal(b1_contract_of);
    reveal(b1_decode_binding);
    reveal(b1_pbuf);
    reveal(b1_plen);
    reveal(b1_psrc);
    reveal(in_stores);
    reveal(out_stores);
    reveal(val_src_ok);
    reveal(src_lo);
    lemma_b1_decode_unit(4);
    lemma_b1_k_q();
    lemma_b1_decode_unit(2);
    lemma_b1_k_norm(1);
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_2_unit_4_port_0();
}

/// Plan 2, unit 4, port 1: no unit from 0 up to 4 writes `b1_b_table(1)`.
pub proof fn lemma_b1_quiet_plan_2_unit_4_port_1()
    ensures
        b1_quiet(2, 0, 4, b1_b_table(1)),
{
    reveal(b1_wbuf);
    reveal(b1_quiet);
    assert(b1_avoid(b1_unit_cid(2, 0), 0, b1_b_table(1)) && b1_avoid(
        b1_unit_cid(2, 0),
        1,
        b1_b_table(1),
    ));
    assert(b1_avoid(b1_unit_cid(2, 1), 0, b1_b_table(1)) && b1_avoid(
        b1_unit_cid(2, 1),
        1,
        b1_b_table(1),
    ));
    assert(b1_avoid(b1_unit_cid(2, 2), 0, b1_b_table(1)) && b1_avoid(
        b1_unit_cid(2, 2),
        1,
        b1_b_table(1),
    ));
    assert(b1_avoid(b1_unit_cid(2, 3), 0, b1_b_table(1)) && b1_avoid(
        b1_unit_cid(2, 3),
        1,
        b1_b_table(1),
    ));
    assert forall|w: int| #![trigger b1_unit_cid(2, w)] 0 <= w < 4 implies b1_avoid(
        b1_unit_cid(2, w),
        0,
        b1_b_table(1),
    ) && b1_avoid(b1_unit_cid(2, w), 1, b1_b_table(1)) by {
        assert(w == 0 || w == 1 || w == 2 || w == 3);
    }
}

/// Plan 2, unit 4, port 1: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_4_port_1()
    requires
        4 < b1_deployment().plans[2].units.len(),
    ensures
        1 < contract_of(b1_deployment(), 2, 4).inputs.len(),
        in_stores(b1_deployment(), 2, 4, 1) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 4, 1), b1_plen(2, 4, 1)),
            target: plan_unit(b1_deployment(), 2, 4).binding.inputs[1],
        }),
        contract_of(b1_deployment(), 2, 4).inputs[1].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 4).binding.inputs[1]),
        val_src_ok(b1_deployment(), 2, 4, in_stores(b1_deployment(), 2, 4, 1), b1_psrc(2, 4, 1)),
        b1_pbuf(2, 4, 1).0 < b1_nbuf(),
        b1_plen(2, 4, 1) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 4, 1)), 4, b1_pbuf(2, 4, 1)),
{
    reveal(b1_contract_of);
    reveal(b1_decode_binding);
    reveal(b1_pbuf);
    reveal(b1_plen);
    reveal(b1_psrc);
    reveal(in_stores);
    reveal(out_stores);
    reveal(val_src_ok);
    reveal(src_lo);
    lemma_b1_decode_unit(4);
    lemma_b1_k_q();
    lemma_b1_entry_plan_2_fact_8();
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_2_unit_4_port_1();
}

/// Plan 2, unit 4: each port's `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_4(p: int)
    requires
        4 < b1_deployment().plans[2].units.len(),
        0 <= p < contract_of(b1_deployment(), 2, 4).inputs.len(),
        !b1_is_kv_window(2, 4, p),
    ensures
        in_stores(b1_deployment(), 2, 4, p) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 4, p), b1_plen(2, 4, p)),
            target: plan_unit(b1_deployment(), 2, 4).binding.inputs[p],
        }),
        contract_of(b1_deployment(), 2, 4).inputs[p].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 4).binding.inputs[p]),
        val_src_ok(b1_deployment(), 2, 4, in_stores(b1_deployment(), 2, 4, p), b1_psrc(2, 4, p)),
        b1_pbuf(2, 4, p).0 < b1_nbuf(),
        b1_plen(2, 4, p) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 4, p)), 4, b1_pbuf(2, 4, p)),
{
    reveal(b1_contract_of);
    lemma_b1_decode_unit(4);
    lemma_b1_k_q();
    if p == 0 {
        lemma_b1_src_plan_2_unit_4_port_0();
    } else if p == 1 {
        lemma_b1_src_plan_2_unit_4_port_1();
    }
}

/// Every port of the decode plan but the KV window: its `Stores`, word-free target, verbatim source
/// and quiet units.
pub proof fn lemma_b1_src_dec(u: int, p: int)
    requires
        0 <= u < b1_deployment().plans[2].units.len(),
        0 <= p < contract_of(b1_deployment(), 2, u).inputs.len(),
        !b1_is_kv_window(2, u, p),
    ensures
        in_stores(b1_deployment(), 2, u, p) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, u, p), b1_plen(2, u, p)),
            target: plan_unit(b1_deployment(), 2, u).binding.inputs[p],
        }),
        contract_of(b1_deployment(), 2, u).inputs[p].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, u).binding.inputs[p]),
        val_src_ok(b1_deployment(), 2, u, in_stores(b1_deployment(), 2, u, p), b1_psrc(2, u, p)),
        b1_pbuf(2, u, p).0 < b1_nbuf(),
        b1_plen(2, u, p) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, u, p)), u, b1_pbuf(2, u, p)),
{
    reveal(b1_contract_of);
    lemma_b1_decode_unit(u);
    if u == 0 {
        lemma_b1_k_pt();
    } else if u == 1 {
        lemma_b1_src_plan_2_unit_1(p);
    } else if u == 2 {
        lemma_b1_src_plan_2_unit_2(p);
    } else if u == 3 {
        lemma_b1_src_plan_2_unit_3(p);
    } else if u == 4 {
        lemma_b1_src_plan_2_unit_4(p);
    } else if u == 5 {
        lemma_b1_src_plan_2_unit_5(p);
    } else if u == 6 {
        lemma_b1_src_plan_2_unit_6(p);
    } else if u == 7 {
        lemma_b1_src_plan_2_unit_7(p);
    } else if u == 8 {
        lemma_b1_src_plan_2_unit_8(p);
    } else if u == 9 {
        lemma_b1_src_plan_2_unit_9(p);
    } else if u == 10 {
        lemma_b1_src_plan_2_unit_10(p);
    } else if u == 11 {
        lemma_b1_src_plan_2_unit_11(p);
    } else if u == 12 {
        lemma_b1_src_plan_2_unit_12(p);
    } else if u == 13 {
        lemma_b1_src_plan_2_unit_13(p);
    } else if u == 14 {
        lemma_b1_src_plan_2_unit_14(p);
    } else {
        lemma_b1_decode_unit(u);
        lemma_b1_k_host_read();
    }
}

/// Every port but the KV window: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src(q: nat, u: int, p: int)
    requires
        q < 3,
        0 <= u < b1_deployment().plans[q as int].units.len(),
        0 <= p < contract_of(b1_deployment(), q, u).inputs.len(),
        !b1_is_kv_window(q, u, p),
    ensures
        in_stores(b1_deployment(), q, u, p) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(q, u, p), b1_plen(q, u, p)),
            target: plan_unit(b1_deployment(), q, u).binding.inputs[p],
        }),
        contract_of(b1_deployment(), q, u).inputs[p].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), q, u).binding.inputs[p]),
        val_src_ok(b1_deployment(), q, u, in_stores(b1_deployment(), q, u, p), b1_psrc(q, u, p)),
        b1_pbuf(q, u, p).0 < b1_nbuf(),
        b1_plen(q, u, p) <= 4,
        b1_quiet(q, src_lo(b1_psrc(q, u, p)), u, b1_pbuf(q, u, p)),
{
    reveal(b1_contract_of);
    if q == 0 {
        lemma_b1_load_unit(u);
        lemma_b1_k_table();
    } else if q == 1 {
        lemma_b1_prefill_unit(u);
        if u == 0 {
            lemma_b1_k_pt();
        } else if u == 1 {
            lemma_b1_src_plan_1_unit_1(p);
        } else {
            lemma_b1_src_plan_1_unit_2(p);
        }
    } else {
        lemma_b1_src_dec(u, p);
    }
}

/// **Every input port but the attention's KV window has a quiet verbatim source**, at every
/// admitted argument (`port_found_any` through its first form, `port_src_found`).
pub proof fn lemma_b1_port_found(q: nat, args: Args, u: int, p: int)
    requires
        q < 3,
        args_ok(b1_deployment(), q, args),
        0 <= u < b1_deployment().plans[q as int].units.len(),
        0 <= p < contract_of(b1_deployment(), q, u).inputs.len(),
        !b1_is_kv_window(q, u, p),
    ensures
        port_found_any(b1_deployment(), q, args, u, p),
{
    reveal(b1_wbuf);
    reveal(b1_pbuf);
    reveal(b1_psrc);
    reveal(port_found_any);
    reveal(port_src_found);
    reveal(vals_quiet);
    reveal(src_lo);
    let d = b1_deployment();
    lemma_b1_src(q, u, p);
    let s = b1_psrc(q, u, p);
    let a = in_stores(d, q, u, p);
    let b = b1_pbuf(q, u, p);
    let len = b1_plen(q, u, p);
    let t = plan_unit(d, q, u).binding.inputs[p];
    assert forall|u3: int, j3: int|
        src_lo(s) <= u3 < u && 0 <= j3 < contract_of(
            d,
            q,
            u3,
        ).events.len() implies #[trigger] writes_miss_at(
        contract_of(d, q, u3).events[j3],
        args,
        a,
    ) by {
        assert(b1_avoid(b1_unit_cid(q, u3), 0, b) && b1_avoid(b1_unit_cid(q, u3), 1, b));
        lemma_b1_avoid_j(b1_unit_cid(q, u3), j3, b);
        lemma_b1_miss_dense(q, args, u3, j3, b, len, t);
    }
    assert(vals_quiet(d, q, args, src_lo(s), u, a));
    lemma_plain_carry(d, q, args, u, a, s);
    assert(src_carry(d, q, args, u, a, s, Seq::<(MemAssert, IntFactSource)>::empty()));
}

/// The load plan's one unit, and its entry and exit facts: the six weights first in both, then the
/// prefix's page word (entry), and the table and that word (exit).
pub proof fn lemma_b1_load_ends()
    ensures
        b1_deployment().plans.len() == 3,
        b1_deployment().plans[0].units.len() == 1,
        b1_deployment().plans[0].exit.len() == 8,
        b1_deployment().plans[0].entry.len() == 7,
        forall|x: int|
            0 <= x < 6 ==> #[trigger] b1_deployment().plans[0].exit[x]
                == b1_deployment().plans[0].entry[x],
        forall|x: int|
            0 <= x < 6 ==> #[trigger] b1_deployment().plans[0].exit[x] == b1_weight_facts()[x],
        b1_deployment().plans[0].exit[6] == b1_table_fact(),
        !(b1_deployment().plans[0].exit[7] is Stores),
{
    lemma_b1_deployment();
    crate::prefix_word::lemma_prefix_uses();
    assert(b1_deployment().plans[0] == b1_plan_load());
}

/// One weight in the load step's exit: its entry fact, with the table unit (writing only the table)
/// after it.
pub proof fn lemma_b1_exit_found_weight(args: Args, x: int)
    requires
        args_ok(b1_deployment(), 0, args),
        0 <= x < 6,
    ensures
        exit_found_any(b1_deployment(), 0, args, x),
{
    reveal(b1_wbuf);
    reveal(exit_found_any);
    reveal(exit_val_found);
    reveal(vals_quiet);
    reveal(val_src_ok);
    reveal(src_lo);
    let d = b1_deployment();
    lemma_b1_load_ends();
    lemma_b1_wordless_all();
    let a = d.plans[0].exit[x];
    let s = ValSrc::Entry(x as nat);
    assert(d.plans[0].entry[x] == a);
    let (b, len, n) = if x == 0 {
        (b1_b_w_norm(0), 2nat, b1_n_w_norm())
    } else if x == 1 {
        (b1_b_w_norm(1), 2nat, b1_n_w_norm())
    } else if x == 2 {
        (b1_b_w_attn(0), 4nat, b1_n_w_attn())
    } else if x == 3 {
        (b1_b_w_mlp(0), 4nat, b1_n_w_mlp())
    } else if x == 4 {
        (b1_b_w_mlp(1), 4nat, b1_n_w_mlp())
    } else {
        (b1_b_w_head(0), 4nat, b1_n_w_head())
    };
    assert(a == MemAssert::Stores { view: b1_v_vec(b, len), target: b1_t_load(n) });
    assert forall|u3: int, j3: int|
        0 <= u3 < 1 && 0 <= j3 < contract_of(
            d,
            0,
            u3,
        ).events.len() implies #[trigger] writes_miss_at(
        contract_of(d, 0, u3).events[j3],
        args,
        a,
    ) by {
        assert(u3 == 0);
        lemma_b1_unit_cid(0, 0);
        lemma_b1_avoid_j(0, j3, b);
        lemma_b1_miss_dense(0, args, 0, j3, b, len, b1_t_load(n));
    }
    lemma_plain_carry(d, 0, args, 1, a, s);
    assert(src_carry(d, 0, args, 1, a, s, Seq::<(MemAssert, IntFactSource)>::empty()));
}

/// The load step's exit: the six weights (its first six entry facts) and the table (its one unit's
/// output).
pub proof fn lemma_b1_exit_found_load(args: Args, x: int)
    requires
        args_ok(b1_deployment(), 0, args),
        0 <= x < b1_deployment().plans[0].exit.len(),
        b1_deployment().plans[0].exit[x] is Stores,
    ensures
        exit_found_any(b1_deployment(), 0, args, x),
{
    lemma_b1_load_ends();
    if x < 6 {
        lemma_b1_exit_found_weight(args, x);
    } else {
        reveal(exit_found_any);
        reveal(exit_val_found);
        reveal(vals_quiet);
        reveal(val_src_ok);
        reveal(out_stores);
        reveal(src_lo);
        let d = b1_deployment();
        lemma_b1_load_unit(0);
        lemma_b1_k_table();
        let a = d.plans[0].exit[x];
        let s = ValSrc::Out(0, 0);
        assert(out_stores(d, 0, 0, 0) == a);
        lemma_plain_carry(d, 0, args, 1, a, s);
        assert(src_carry(d, 0, args, 1, a, s, Seq::<(MemAssert, IntFactSource)>::empty()));
    }
}

/// The prefill's exit: the last unit's output, with no unit after it.
pub proof fn lemma_b1_exit_found_prefill(args: Args, x: int)
    requires
        args_ok(b1_deployment(), 1, args),
        0 <= x < b1_deployment().plans[1].exit.len(),
        b1_deployment().plans[1].exit[x] is Stores,
    ensures
        exit_found_any(b1_deployment(), 1, args, x),
{
    reveal(b1_contract_of);
    reveal(exit_found_any);
    reveal(exit_val_found);
    reveal(vals_quiet);
    reveal(val_src_ok);
    reveal(out_stores);
    reveal(src_lo);
    let d = b1_deployment();
    lemma_b1_deployment();
    crate::prefix_word::lemma_prefix_uses();
    let a = d.plans[1].exit[x];
    assert(d.plans[1] == b1_plan_prefill());
    assert(d.plans[1].units.len() == 3 && x == 0);
    lemma_b1_prefill_unit(2);
    lemma_b1_k_kv();
    let s = ValSrc::Out(2, 0);
    assert(out_stores(d, 1, 2, 0) == a);
    lemma_plain_carry(d, 1, args, 3, a, s);
    assert(src_carry(d, 1, args, 3, a, s, Seq::<(MemAssert, IntFactSource)>::empty()));
}

/// The decode's exit has one value, its first fact.
proof fn lemma_b1_decode_exit_first(x: int)
    requires
        0 <= x < b1_deployment().plans[2].exit.len(),
        b1_deployment().plans[2].exit[x] is Stores,
    ensures
        x == 0,
{
    lemma_b1_deployment();
    crate::prefix_word::lemma_prefix_uses();
}

/// The host's read writes nothing where the token lies.
proof fn lemma_b1_host_read_misses(args: Args, j: int)
    requires
        args_ok(b1_deployment(), 2, args),
        0 <= j < contract_of(b1_deployment(), 2, 15).events.len(),
    ensures
        writes_miss_at(
            contract_of(b1_deployment(), 2, 15).events[j],
            args,
            MemAssert::Stores {
                view: b1_v_vec(b1_b_next_host(), 1),
                target: b1_t_cur(b1_n_next()),
            },
        ),
{
    reveal(b1_contract_of);
    reveal(b1_wbuf);
    reveal(b1_decode_binding);
    lemma_b1_deployment();
    lemma_b1_wordless_all();
    lemma_b1_unit_cid(2, 15);
    lemma_b1_avoid_j(16, j, b1_b_next_host());
    lemma_b1_miss_dense(2, args, 15, j, b1_b_next_host(), 1, b1_t_cur(b1_n_next()));
}

/// The decode's exit: the token that the readback (unit 14) copies to the host; only the host's
/// read (unit 15), which writes nothing, runs after it.
pub proof fn lemma_b1_exit_found_decode(args: Args, x: int)
    requires
        args_ok(b1_deployment(), 2, args),
        0 <= x < b1_deployment().plans[2].exit.len(),
        b1_deployment().plans[2].exit[x] is Stores,
    ensures
        exit_found_any(b1_deployment(), 2, args, x),
{
    reveal(b1_contract_of);
    reveal(b1_wbuf);
    reveal(b1_decode_binding);
    reveal(exit_found_any);
    reveal(exit_val_found);
    reveal(vals_quiet);
    reveal(val_src_ok);
    reveal(out_stores);
    reveal(src_lo);
    let d = b1_deployment();
    lemma_b1_deployment();
    lemma_b1_decode_exit_first(x);
    let a = d.plans[2].exit[x];
    assert(d.plans[2] == b1_plan_decode());
    assert(d.plans[2].units.len() == 16 && x == 0);
    lemma_b1_decode_unit(14);
    lemma_b1_k_readback();
    lemma_b1_wordless_all();
    let s = ValSrc::Out(14, 0);
    assert(out_stores(d, 2, 14, 0) == a);
    let t = b1_t_cur(b1_n_next());
    assert(a == MemAssert::Stores { view: b1_v_vec(b1_b_next_host(), 1), target: t });
    assert forall|u3: int, j3: int|
        15 <= u3 < 16 && 0 <= j3 < contract_of(
            d,
            2,
            u3,
        ).events.len() implies #[trigger] writes_miss_at(
        contract_of(d, 2, u3).events[j3],
        args,
        a,
    ) by {
        lemma_b1_host_read_misses(args, j3);
    }
    lemma_plain_carry(d, 2, args, 16, a, s);
    assert(src_carry(d, 2, args, 16, a, s, Seq::<(MemAssert, IntFactSource)>::empty()));
}

/// **Every `Stores` exit fact has a quiet verbatim source**.
pub proof fn lemma_b1_exit_found(q: nat, args: Args, x: int)
    requires
        q < 3,
        args_ok(b1_deployment(), q, args),
        0 <= x < b1_deployment().plans[q as int].exit.len(),
        b1_deployment().plans[q as int].exit[x] is Stores,
    ensures
        exit_found_any(b1_deployment(), q, args, x),
{
    if q == 0 {
        lemma_b1_exit_found_load(args, x);
    } else if q == 1 {
        lemma_b1_exit_found_prefill(args, x);
    } else {
        lemma_b1_exit_found_decode(args, x);
    }
}

} // verus!
