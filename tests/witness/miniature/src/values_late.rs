//! The sources of the decode plan's ports, units 5 to 14 (`values` has the port tables such as
//! `b1_psrc`, the earlier units and the exits).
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
use crate::values::*;
use vstd::prelude::*;

verus! {

/// Plan 2, unit 5, port 0: no unit from 5 up to 5 writes `b1_b_q(1)`.
pub proof fn lemma_b1_quiet_plan_2_unit_5_port_0()
    ensures
        b1_quiet(2, 5, 5, b1_b_q(1)),
{
    reveal(b1_quiet);
    assert forall|w: int| #![trigger b1_unit_cid(2, w)] 5 <= w < 5 implies b1_avoid(
        b1_unit_cid(2, w),
        0,
        b1_b_q(1),
    ) && b1_avoid(b1_unit_cid(2, w), 1, b1_b_q(1)) by {
        assert(false);
    }
}

/// Plan 2, unit 5, port 0: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_5_port_0()
    requires
        5 < b1_deployment().plans[2].units.len(),
    ensures
        0 < contract_of(b1_deployment(), 2, 5).inputs.len(),
        in_stores(b1_deployment(), 2, 5, 0) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 5, 0), b1_plen(2, 5, 0)),
            target: plan_unit(b1_deployment(), 2, 5).binding.inputs[0],
        }),
        contract_of(b1_deployment(), 2, 5).inputs[0].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 5).binding.inputs[0]),
        val_src_ok(b1_deployment(), 2, 5, in_stores(b1_deployment(), 2, 5, 0), b1_psrc(2, 5, 0)),
        b1_pbuf(2, 5, 0).0 < b1_nbuf(),
        b1_plen(2, 5, 0) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 5, 0)), 5, b1_pbuf(2, 5, 0)),
{
    reveal(b1_contract_of);
    reveal(b1_copy);
    reveal(b1_decode_binding);
    reveal(b1_pbuf);
    reveal(b1_plen);
    reveal(b1_psrc);
    reveal(in_stores);
    reveal(out_stores);
    reveal(val_src_ok);
    reveal(src_lo);
    lemma_b1_decode_unit(5);
    lemma_b1_k_copy_q();
    lemma_b1_decode_unit(4);
    lemma_b1_k_q();
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_2_unit_5_port_0();
}

/// Plan 2, unit 5: each port's `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_5(p: int)
    requires
        5 < b1_deployment().plans[2].units.len(),
        0 <= p < contract_of(b1_deployment(), 2, 5).inputs.len(),
        !b1_is_kv_window(2, 5, p),
    ensures
        in_stores(b1_deployment(), 2, 5, p) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 5, p), b1_plen(2, 5, p)),
            target: plan_unit(b1_deployment(), 2, 5).binding.inputs[p],
        }),
        contract_of(b1_deployment(), 2, 5).inputs[p].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 5).binding.inputs[p]),
        val_src_ok(b1_deployment(), 2, 5, in_stores(b1_deployment(), 2, 5, p), b1_psrc(2, 5, p)),
        b1_pbuf(2, 5, p).0 < b1_nbuf(),
        b1_plen(2, 5, p) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 5, p)), 5, b1_pbuf(2, 5, p)),
{
    reveal(b1_contract_of);
    reveal(b1_copy);
    lemma_b1_decode_unit(5);
    lemma_b1_k_copy_q();
    if p == 0 {
        lemma_b1_src_plan_2_unit_5_port_0();
    }
}

/// Plan 2, unit 6, port 0: no unit from 6 up to 6 writes `b1_b_q(0)`.
pub proof fn lemma_b1_quiet_plan_2_unit_6_port_0()
    ensures
        b1_quiet(2, 6, 6, b1_b_q(0)),
{
    reveal(b1_quiet);
    assert forall|w: int| #![trigger b1_unit_cid(2, w)] 6 <= w < 6 implies b1_avoid(
        b1_unit_cid(2, w),
        0,
        b1_b_q(0),
    ) && b1_avoid(b1_unit_cid(2, w), 1, b1_b_q(0)) by {
        assert(false);
    }
}

/// Plan 2, unit 6, port 0: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_6_port_0()
    requires
        6 < b1_deployment().plans[2].units.len(),
    ensures
        0 < contract_of(b1_deployment(), 2, 6).inputs.len(),
        in_stores(b1_deployment(), 2, 6, 0) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 6, 0), b1_plen(2, 6, 0)),
            target: plan_unit(b1_deployment(), 2, 6).binding.inputs[0],
        }),
        contract_of(b1_deployment(), 2, 6).inputs[0].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 6).binding.inputs[0]),
        val_src_ok(b1_deployment(), 2, 6, in_stores(b1_deployment(), 2, 6, 0), b1_psrc(2, 6, 0)),
        b1_pbuf(2, 6, 0).0 < b1_nbuf(),
        b1_plen(2, 6, 0) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 6, 0)), 6, b1_pbuf(2, 6, 0)),
{
    reveal(b1_contract_of);
    reveal(b1_copy);
    reveal(b1_decode_binding);
    reveal(b1_pbuf);
    reveal(b1_plen);
    reveal(b1_psrc);
    reveal(in_stores);
    reveal(out_stores);
    reveal(val_src_ok);
    reveal(src_lo);
    lemma_b1_decode_unit(6);
    lemma_b1_k_attn();
    lemma_b1_decode_unit(5);
    lemma_b1_k_copy_q();
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_2_unit_6_port_0();
}

/// Plan 2, unit 6: each port's `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_6(p: int)
    requires
        6 < b1_deployment().plans[2].units.len(),
        0 <= p < contract_of(b1_deployment(), 2, 6).inputs.len(),
        !b1_is_kv_window(2, 6, p),
    ensures
        in_stores(b1_deployment(), 2, 6, p) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 6, p), b1_plen(2, 6, p)),
            target: plan_unit(b1_deployment(), 2, 6).binding.inputs[p],
        }),
        contract_of(b1_deployment(), 2, 6).inputs[p].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 6).binding.inputs[p]),
        val_src_ok(b1_deployment(), 2, 6, in_stores(b1_deployment(), 2, 6, p), b1_psrc(2, 6, p)),
        b1_pbuf(2, 6, p).0 < b1_nbuf(),
        b1_plen(2, 6, p) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 6, p)), 6, b1_pbuf(2, 6, p)),
{
    reveal(b1_contract_of);
    lemma_b1_decode_unit(6);
    lemma_b1_k_attn();
    if p == 0 {
        lemma_b1_src_plan_2_unit_6_port_0();
    }
}

/// Plan 2, unit 7, port 0: no unit from 0 up to 7 writes `b1_b_tok(0)`.
pub proof fn lemma_b1_quiet_plan_2_unit_7_port_0()
    ensures
        b1_quiet(2, 0, 7, b1_b_tok(0)),
{
    reveal(b1_wbuf);
    reveal(b1_quiet);
    assert(b1_avoid(b1_unit_cid(2, 0), 0, b1_b_tok(0)) && b1_avoid(
        b1_unit_cid(2, 0),
        1,
        b1_b_tok(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 1), 0, b1_b_tok(0)) && b1_avoid(
        b1_unit_cid(2, 1),
        1,
        b1_b_tok(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 2), 0, b1_b_tok(0)) && b1_avoid(
        b1_unit_cid(2, 2),
        1,
        b1_b_tok(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 3), 0, b1_b_tok(0)) && b1_avoid(
        b1_unit_cid(2, 3),
        1,
        b1_b_tok(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 4), 0, b1_b_tok(0)) && b1_avoid(
        b1_unit_cid(2, 4),
        1,
        b1_b_tok(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 5), 0, b1_b_tok(0)) && b1_avoid(
        b1_unit_cid(2, 5),
        1,
        b1_b_tok(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 6), 0, b1_b_tok(0)) && b1_avoid(
        b1_unit_cid(2, 6),
        1,
        b1_b_tok(0),
    ));
    assert forall|w: int| #![trigger b1_unit_cid(2, w)] 0 <= w < 7 implies b1_avoid(
        b1_unit_cid(2, w),
        0,
        b1_b_tok(0),
    ) && b1_avoid(b1_unit_cid(2, w), 1, b1_b_tok(0)) by {
        assert(w == 0 || w == 1 || w == 2 || w == 3 || w == 4 || w == 5 || w == 6);
    }
}

/// Plan 2, unit 7, port 0: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_7_port_0()
    requires
        7 < b1_deployment().plans[2].units.len(),
    ensures
        0 < contract_of(b1_deployment(), 2, 7).inputs.len(),
        in_stores(b1_deployment(), 2, 7, 0) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 7, 0), b1_plen(2, 7, 0)),
            target: plan_unit(b1_deployment(), 2, 7).binding.inputs[0],
        }),
        contract_of(b1_deployment(), 2, 7).inputs[0].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 7).binding.inputs[0]),
        val_src_ok(b1_deployment(), 2, 7, in_stores(b1_deployment(), 2, 7, 0), b1_psrc(2, 7, 0)),
        b1_pbuf(2, 7, 0).0 < b1_nbuf(),
        b1_plen(2, 7, 0) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 7, 0)), 7, b1_pbuf(2, 7, 0)),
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
    lemma_b1_decode_unit(7);
    lemma_b1_k_fused();
    lemma_b1_entry_plan_2_fact_0();
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_2_unit_7_port_0();
}

/// Plan 2, unit 7, port 1: no unit from 7 up to 7 writes `b1_b_att(0)`.
pub proof fn lemma_b1_quiet_plan_2_unit_7_port_1()
    ensures
        b1_quiet(2, 7, 7, b1_b_att(0)),
{
    reveal(b1_quiet);
    assert forall|w: int| #![trigger b1_unit_cid(2, w)] 7 <= w < 7 implies b1_avoid(
        b1_unit_cid(2, w),
        0,
        b1_b_att(0),
    ) && b1_avoid(b1_unit_cid(2, w), 1, b1_b_att(0)) by {
        assert(false);
    }
}

/// Plan 2, unit 7, port 1: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_7_port_1()
    requires
        7 < b1_deployment().plans[2].units.len(),
    ensures
        1 < contract_of(b1_deployment(), 2, 7).inputs.len(),
        in_stores(b1_deployment(), 2, 7, 1) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 7, 1), b1_plen(2, 7, 1)),
            target: plan_unit(b1_deployment(), 2, 7).binding.inputs[1],
        }),
        contract_of(b1_deployment(), 2, 7).inputs[1].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 7).binding.inputs[1]),
        val_src_ok(b1_deployment(), 2, 7, in_stores(b1_deployment(), 2, 7, 1), b1_psrc(2, 7, 1)),
        b1_pbuf(2, 7, 1).0 < b1_nbuf(),
        b1_plen(2, 7, 1) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 7, 1)), 7, b1_pbuf(2, 7, 1)),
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
    lemma_b1_decode_unit(7);
    lemma_b1_k_fused();
    lemma_b1_decode_unit(6);
    lemma_b1_k_attn();
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_2_unit_7_port_1();
}

/// Plan 2, unit 7: each port's `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_7(p: int)
    requires
        7 < b1_deployment().plans[2].units.len(),
        0 <= p < contract_of(b1_deployment(), 2, 7).inputs.len(),
        !b1_is_kv_window(2, 7, p),
    ensures
        in_stores(b1_deployment(), 2, 7, p) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 7, p), b1_plen(2, 7, p)),
            target: plan_unit(b1_deployment(), 2, 7).binding.inputs[p],
        }),
        contract_of(b1_deployment(), 2, 7).inputs[p].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 7).binding.inputs[p]),
        val_src_ok(b1_deployment(), 2, 7, in_stores(b1_deployment(), 2, 7, p), b1_psrc(2, 7, p)),
        b1_pbuf(2, 7, p).0 < b1_nbuf(),
        b1_plen(2, 7, p) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 7, p)), 7, b1_pbuf(2, 7, p)),
{
    reveal(b1_contract_of);
    lemma_b1_decode_unit(7);
    lemma_b1_k_fused();
    if p == 0 {
        lemma_b1_src_plan_2_unit_7_port_0();
    } else if p == 1 {
        lemma_b1_src_plan_2_unit_7_port_1();
    }
}

/// Plan 2, unit 8, port 0: no unit from 8 up to 8 writes `b1_b_act(0)`.
pub proof fn lemma_b1_quiet_plan_2_unit_8_port_0()
    ensures
        b1_quiet(2, 8, 8, b1_b_act(0)),
{
    reveal(b1_quiet);
    assert forall|w: int| #![trigger b1_unit_cid(2, w)] 8 <= w < 8 implies b1_avoid(
        b1_unit_cid(2, w),
        0,
        b1_b_act(0),
    ) && b1_avoid(b1_unit_cid(2, w), 1, b1_b_act(0)) by {
        assert(false);
    }
}

/// Plan 2, unit 8, port 0: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_8_port_0()
    requires
        8 < b1_deployment().plans[2].units.len(),
    ensures
        0 < contract_of(b1_deployment(), 2, 8).inputs.len(),
        in_stores(b1_deployment(), 2, 8, 0) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 8, 0), b1_plen(2, 8, 0)),
            target: plan_unit(b1_deployment(), 2, 8).binding.inputs[0],
        }),
        contract_of(b1_deployment(), 2, 8).inputs[0].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 8).binding.inputs[0]),
        val_src_ok(b1_deployment(), 2, 8, in_stores(b1_deployment(), 2, 8, 0), b1_psrc(2, 8, 0)),
        b1_pbuf(2, 8, 0).0 < b1_nbuf(),
        b1_plen(2, 8, 0) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 8, 0)), 8, b1_pbuf(2, 8, 0)),
{
    reveal(b1_contract_of);
    reveal(b1_copy);
    reveal(b1_decode_binding);
    reveal(b1_pbuf);
    reveal(b1_plen);
    reveal(b1_psrc);
    reveal(in_stores);
    reveal(out_stores);
    reveal(val_src_ok);
    reveal(src_lo);
    lemma_b1_decode_unit(8);
    lemma_b1_k_copy_act();
    lemma_b1_decode_unit(7);
    lemma_b1_k_fused();
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_2_unit_8_port_0();
}

/// Plan 2, unit 8: each port's `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_8(p: int)
    requires
        8 < b1_deployment().plans[2].units.len(),
        0 <= p < contract_of(b1_deployment(), 2, 8).inputs.len(),
        !b1_is_kv_window(2, 8, p),
    ensures
        in_stores(b1_deployment(), 2, 8, p) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 8, p), b1_plen(2, 8, p)),
            target: plan_unit(b1_deployment(), 2, 8).binding.inputs[p],
        }),
        contract_of(b1_deployment(), 2, 8).inputs[p].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 8).binding.inputs[p]),
        val_src_ok(b1_deployment(), 2, 8, in_stores(b1_deployment(), 2, 8, p), b1_psrc(2, 8, p)),
        b1_pbuf(2, 8, p).0 < b1_nbuf(),
        b1_plen(2, 8, p) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 8, p)), 8, b1_pbuf(2, 8, p)),
{
    reveal(b1_contract_of);
    reveal(b1_copy);
    lemma_b1_decode_unit(8);
    lemma_b1_k_copy_act();
    if p == 0 {
        lemma_b1_src_plan_2_unit_8_port_0();
    }
}

/// Plan 2, unit 9, port 0: no unit from 8 up to 9 writes `b1_b_act(0)`.
pub proof fn lemma_b1_quiet_plan_2_unit_9_port_0()
    ensures
        b1_quiet(2, 8, 9, b1_b_act(0)),
{
    reveal(b1_wbuf);
    reveal(b1_quiet);
    assert(b1_avoid(b1_unit_cid(2, 8), 0, b1_b_act(0)) && b1_avoid(
        b1_unit_cid(2, 8),
        1,
        b1_b_act(0),
    ));
    assert forall|w: int| #![trigger b1_unit_cid(2, w)] 8 <= w < 9 implies b1_avoid(
        b1_unit_cid(2, w),
        0,
        b1_b_act(0),
    ) && b1_avoid(b1_unit_cid(2, w), 1, b1_b_act(0)) by {
        assert(w == 8);
    }
}

/// Plan 2, unit 9, port 0: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_9_port_0()
    requires
        9 < b1_deployment().plans[2].units.len(),
    ensures
        0 < contract_of(b1_deployment(), 2, 9).inputs.len(),
        in_stores(b1_deployment(), 2, 9, 0) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 9, 0), b1_plen(2, 9, 0)),
            target: plan_unit(b1_deployment(), 2, 9).binding.inputs[0],
        }),
        contract_of(b1_deployment(), 2, 9).inputs[0].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 9).binding.inputs[0]),
        val_src_ok(b1_deployment(), 2, 9, in_stores(b1_deployment(), 2, 9, 0), b1_psrc(2, 9, 0)),
        b1_pbuf(2, 9, 0).0 < b1_nbuf(),
        b1_plen(2, 9, 0) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 9, 0)), 9, b1_pbuf(2, 9, 0)),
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
    lemma_b1_decode_unit(9);
    lemma_b1_k_mlp_part(0);
    lemma_b1_decode_unit(7);
    lemma_b1_k_fused();
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_2_unit_9_port_0();
}

/// Plan 2, unit 9, port 1: no unit from 0 up to 9 writes `b1_b_w_mlp(0)`.
pub proof fn lemma_b1_quiet_plan_2_unit_9_port_1()
    ensures
        b1_quiet(2, 0, 9, b1_b_w_mlp(0)),
{
    reveal(b1_wbuf);
    reveal(b1_quiet);
    assert(b1_avoid(b1_unit_cid(2, 0), 0, b1_b_w_mlp(0)) && b1_avoid(
        b1_unit_cid(2, 0),
        1,
        b1_b_w_mlp(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 1), 0, b1_b_w_mlp(0)) && b1_avoid(
        b1_unit_cid(2, 1),
        1,
        b1_b_w_mlp(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 2), 0, b1_b_w_mlp(0)) && b1_avoid(
        b1_unit_cid(2, 2),
        1,
        b1_b_w_mlp(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 3), 0, b1_b_w_mlp(0)) && b1_avoid(
        b1_unit_cid(2, 3),
        1,
        b1_b_w_mlp(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 4), 0, b1_b_w_mlp(0)) && b1_avoid(
        b1_unit_cid(2, 4),
        1,
        b1_b_w_mlp(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 5), 0, b1_b_w_mlp(0)) && b1_avoid(
        b1_unit_cid(2, 5),
        1,
        b1_b_w_mlp(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 6), 0, b1_b_w_mlp(0)) && b1_avoid(
        b1_unit_cid(2, 6),
        1,
        b1_b_w_mlp(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 7), 0, b1_b_w_mlp(0)) && b1_avoid(
        b1_unit_cid(2, 7),
        1,
        b1_b_w_mlp(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 8), 0, b1_b_w_mlp(0)) && b1_avoid(
        b1_unit_cid(2, 8),
        1,
        b1_b_w_mlp(0),
    ));
    assert forall|w: int| #![trigger b1_unit_cid(2, w)] 0 <= w < 9 implies b1_avoid(
        b1_unit_cid(2, w),
        0,
        b1_b_w_mlp(0),
    ) && b1_avoid(b1_unit_cid(2, w), 1, b1_b_w_mlp(0)) by {
        assert(w == 0 || w == 1 || w == 2 || w == 3 || w == 4 || w == 5 || w == 6 || w == 7 || w
            == 8);
    }
}

/// Plan 2, unit 9, port 1: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_9_port_1()
    requires
        9 < b1_deployment().plans[2].units.len(),
    ensures
        1 < contract_of(b1_deployment(), 2, 9).inputs.len(),
        in_stores(b1_deployment(), 2, 9, 1) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 9, 1), b1_plen(2, 9, 1)),
            target: plan_unit(b1_deployment(), 2, 9).binding.inputs[1],
        }),
        contract_of(b1_deployment(), 2, 9).inputs[1].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 9).binding.inputs[1]),
        val_src_ok(b1_deployment(), 2, 9, in_stores(b1_deployment(), 2, 9, 1), b1_psrc(2, 9, 1)),
        b1_pbuf(2, 9, 1).0 < b1_nbuf(),
        b1_plen(2, 9, 1) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 9, 1)), 9, b1_pbuf(2, 9, 1)),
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
    lemma_b1_decode_unit(9);
    lemma_b1_k_mlp_part(0);
    lemma_b1_entry_plan_2_fact_5();
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_2_unit_9_port_1();
}

/// Plan 2, unit 9: each port's `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_9(p: int)
    requires
        9 < b1_deployment().plans[2].units.len(),
        0 <= p < contract_of(b1_deployment(), 2, 9).inputs.len(),
        !b1_is_kv_window(2, 9, p),
    ensures
        in_stores(b1_deployment(), 2, 9, p) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 9, p), b1_plen(2, 9, p)),
            target: plan_unit(b1_deployment(), 2, 9).binding.inputs[p],
        }),
        contract_of(b1_deployment(), 2, 9).inputs[p].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 9).binding.inputs[p]),
        val_src_ok(b1_deployment(), 2, 9, in_stores(b1_deployment(), 2, 9, p), b1_psrc(2, 9, p)),
        b1_pbuf(2, 9, p).0 < b1_nbuf(),
        b1_plen(2, 9, p) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 9, p)), 9, b1_pbuf(2, 9, p)),
{
    reveal(b1_contract_of);
    lemma_b1_decode_unit(9);
    lemma_b1_k_mlp_part(0);
    if p == 0 {
        lemma_b1_src_plan_2_unit_9_port_0();
    } else if p == 1 {
        lemma_b1_src_plan_2_unit_9_port_1();
    }
}

/// Plan 2, unit 10, port 0: no unit from 9 up to 10 writes `b1_b_act(1)`.
pub proof fn lemma_b1_quiet_plan_2_unit_10_port_0()
    ensures
        b1_quiet(2, 9, 10, b1_b_act(1)),
{
    reveal(b1_wbuf);
    reveal(b1_quiet);
    assert(b1_avoid(b1_unit_cid(2, 9), 0, b1_b_act(1)) && b1_avoid(
        b1_unit_cid(2, 9),
        1,
        b1_b_act(1),
    ));
    assert forall|w: int| #![trigger b1_unit_cid(2, w)] 9 <= w < 10 implies b1_avoid(
        b1_unit_cid(2, w),
        0,
        b1_b_act(1),
    ) && b1_avoid(b1_unit_cid(2, w), 1, b1_b_act(1)) by {
        assert(w == 9);
    }
}

/// Plan 2, unit 10, port 0: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_10_port_0()
    requires
        10 < b1_deployment().plans[2].units.len(),
    ensures
        0 < contract_of(b1_deployment(), 2, 10).inputs.len(),
        in_stores(b1_deployment(), 2, 10, 0) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 10, 0), b1_plen(2, 10, 0)),
            target: plan_unit(b1_deployment(), 2, 10).binding.inputs[0],
        }),
        contract_of(b1_deployment(), 2, 10).inputs[0].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 10).binding.inputs[0]),
        val_src_ok(b1_deployment(), 2, 10, in_stores(b1_deployment(), 2, 10, 0), b1_psrc(2, 10, 0)),
        b1_pbuf(2, 10, 0).0 < b1_nbuf(),
        b1_plen(2, 10, 0) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 10, 0)), 10, b1_pbuf(2, 10, 0)),
{
    reveal(b1_contract_of);
    reveal(b1_copy);
    reveal(b1_decode_binding);
    reveal(b1_pbuf);
    reveal(b1_plen);
    reveal(b1_psrc);
    reveal(in_stores);
    reveal(out_stores);
    reveal(val_src_ok);
    reveal(src_lo);
    lemma_b1_decode_unit(10);
    lemma_b1_k_mlp_part(1);
    lemma_b1_decode_unit(8);
    lemma_b1_k_copy_act();
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_2_unit_10_port_0();
}

/// Plan 2, unit 10, port 1: no unit from 0 up to 10 writes `b1_b_w_mlp(1)`.
pub proof fn lemma_b1_quiet_plan_2_unit_10_port_1()
    ensures
        b1_quiet(2, 0, 10, b1_b_w_mlp(1)),
{
    reveal(b1_wbuf);
    reveal(b1_quiet);
    assert(b1_avoid(b1_unit_cid(2, 0), 0, b1_b_w_mlp(1)) && b1_avoid(
        b1_unit_cid(2, 0),
        1,
        b1_b_w_mlp(1),
    ));
    assert(b1_avoid(b1_unit_cid(2, 1), 0, b1_b_w_mlp(1)) && b1_avoid(
        b1_unit_cid(2, 1),
        1,
        b1_b_w_mlp(1),
    ));
    assert(b1_avoid(b1_unit_cid(2, 2), 0, b1_b_w_mlp(1)) && b1_avoid(
        b1_unit_cid(2, 2),
        1,
        b1_b_w_mlp(1),
    ));
    assert(b1_avoid(b1_unit_cid(2, 3), 0, b1_b_w_mlp(1)) && b1_avoid(
        b1_unit_cid(2, 3),
        1,
        b1_b_w_mlp(1),
    ));
    assert(b1_avoid(b1_unit_cid(2, 4), 0, b1_b_w_mlp(1)) && b1_avoid(
        b1_unit_cid(2, 4),
        1,
        b1_b_w_mlp(1),
    ));
    assert(b1_avoid(b1_unit_cid(2, 5), 0, b1_b_w_mlp(1)) && b1_avoid(
        b1_unit_cid(2, 5),
        1,
        b1_b_w_mlp(1),
    ));
    assert(b1_avoid(b1_unit_cid(2, 6), 0, b1_b_w_mlp(1)) && b1_avoid(
        b1_unit_cid(2, 6),
        1,
        b1_b_w_mlp(1),
    ));
    assert(b1_avoid(b1_unit_cid(2, 7), 0, b1_b_w_mlp(1)) && b1_avoid(
        b1_unit_cid(2, 7),
        1,
        b1_b_w_mlp(1),
    ));
    assert(b1_avoid(b1_unit_cid(2, 8), 0, b1_b_w_mlp(1)) && b1_avoid(
        b1_unit_cid(2, 8),
        1,
        b1_b_w_mlp(1),
    ));
    assert(b1_avoid(b1_unit_cid(2, 9), 0, b1_b_w_mlp(1)) && b1_avoid(
        b1_unit_cid(2, 9),
        1,
        b1_b_w_mlp(1),
    ));
    assert forall|w: int| #![trigger b1_unit_cid(2, w)] 0 <= w < 10 implies b1_avoid(
        b1_unit_cid(2, w),
        0,
        b1_b_w_mlp(1),
    ) && b1_avoid(b1_unit_cid(2, w), 1, b1_b_w_mlp(1)) by {
        assert(w == 0 || w == 1 || w == 2 || w == 3 || w == 4 || w == 5 || w == 6 || w == 7 || w
            == 8 || w == 9);
    }
}

/// Plan 2, unit 10, port 1: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_10_port_1()
    requires
        10 < b1_deployment().plans[2].units.len(),
    ensures
        1 < contract_of(b1_deployment(), 2, 10).inputs.len(),
        in_stores(b1_deployment(), 2, 10, 1) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 10, 1), b1_plen(2, 10, 1)),
            target: plan_unit(b1_deployment(), 2, 10).binding.inputs[1],
        }),
        contract_of(b1_deployment(), 2, 10).inputs[1].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 10).binding.inputs[1]),
        val_src_ok(b1_deployment(), 2, 10, in_stores(b1_deployment(), 2, 10, 1), b1_psrc(2, 10, 1)),
        b1_pbuf(2, 10, 1).0 < b1_nbuf(),
        b1_plen(2, 10, 1) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 10, 1)), 10, b1_pbuf(2, 10, 1)),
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
    lemma_b1_decode_unit(10);
    lemma_b1_k_mlp_part(1);
    lemma_b1_entry_plan_2_fact_6();
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_2_unit_10_port_1();
}

/// Plan 2, unit 10: each port's `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_10(p: int)
    requires
        10 < b1_deployment().plans[2].units.len(),
        0 <= p < contract_of(b1_deployment(), 2, 10).inputs.len(),
        !b1_is_kv_window(2, 10, p),
    ensures
        in_stores(b1_deployment(), 2, 10, p) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 10, p), b1_plen(2, 10, p)),
            target: plan_unit(b1_deployment(), 2, 10).binding.inputs[p],
        }),
        contract_of(b1_deployment(), 2, 10).inputs[p].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 10).binding.inputs[p]),
        val_src_ok(b1_deployment(), 2, 10, in_stores(b1_deployment(), 2, 10, p), b1_psrc(2, 10, p)),
        b1_pbuf(2, 10, p).0 < b1_nbuf(),
        b1_plen(2, 10, p) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 10, p)), 10, b1_pbuf(2, 10, p)),
{
    reveal(b1_contract_of);
    lemma_b1_decode_unit(10);
    lemma_b1_k_mlp_part(1);
    if p == 0 {
        lemma_b1_src_plan_2_unit_10_port_0();
    } else if p == 1 {
        lemma_b1_src_plan_2_unit_10_port_1();
    }
}

/// Plan 2, unit 11, port 0: no unit from 10 up to 11 writes `b1_b_ar(0)`.
pub proof fn lemma_b1_quiet_plan_2_unit_11_port_0()
    ensures
        b1_quiet(2, 10, 11, b1_b_ar(0)),
{
    reveal(b1_wbuf);
    reveal(b1_quiet);
    assert(b1_avoid(b1_unit_cid(2, 10), 0, b1_b_ar(0)) && b1_avoid(
        b1_unit_cid(2, 10),
        1,
        b1_b_ar(0),
    ));
    assert forall|w: int| #![trigger b1_unit_cid(2, w)] 10 <= w < 11 implies b1_avoid(
        b1_unit_cid(2, w),
        0,
        b1_b_ar(0),
    ) && b1_avoid(b1_unit_cid(2, w), 1, b1_b_ar(0)) by {
        assert(w == 10);
    }
}

/// Plan 2, unit 11, port 0: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_11_port_0()
    requires
        11 < b1_deployment().plans[2].units.len(),
    ensures
        0 < contract_of(b1_deployment(), 2, 11).inputs.len(),
        in_stores(b1_deployment(), 2, 11, 0) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 11, 0), b1_plen(2, 11, 0)),
            target: plan_unit(b1_deployment(), 2, 11).binding.inputs[0],
        }),
        contract_of(b1_deployment(), 2, 11).inputs[0].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 11).binding.inputs[0]),
        val_src_ok(b1_deployment(), 2, 11, in_stores(b1_deployment(), 2, 11, 0), b1_psrc(2, 11, 0)),
        b1_pbuf(2, 11, 0).0 < b1_nbuf(),
        b1_plen(2, 11, 0) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 11, 0)), 11, b1_pbuf(2, 11, 0)),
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
    lemma_b1_decode_unit(11);
    lemma_b1_k_allreduce();
    lemma_b1_decode_unit(9);
    lemma_b1_k_mlp_part(0);
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_2_unit_11_port_0();
}

/// Plan 2, unit 11, port 1: no unit from 11 up to 11 writes `b1_b_ar(1)`.
pub proof fn lemma_b1_quiet_plan_2_unit_11_port_1()
    ensures
        b1_quiet(2, 11, 11, b1_b_ar(1)),
{
    reveal(b1_quiet);
    assert forall|w: int| #![trigger b1_unit_cid(2, w)] 11 <= w < 11 implies b1_avoid(
        b1_unit_cid(2, w),
        0,
        b1_b_ar(1),
    ) && b1_avoid(b1_unit_cid(2, w), 1, b1_b_ar(1)) by {
        assert(false);
    }
}

/// Plan 2, unit 11, port 1: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_11_port_1()
    requires
        11 < b1_deployment().plans[2].units.len(),
    ensures
        1 < contract_of(b1_deployment(), 2, 11).inputs.len(),
        in_stores(b1_deployment(), 2, 11, 1) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 11, 1), b1_plen(2, 11, 1)),
            target: plan_unit(b1_deployment(), 2, 11).binding.inputs[1],
        }),
        contract_of(b1_deployment(), 2, 11).inputs[1].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 11).binding.inputs[1]),
        val_src_ok(b1_deployment(), 2, 11, in_stores(b1_deployment(), 2, 11, 1), b1_psrc(2, 11, 1)),
        b1_pbuf(2, 11, 1).0 < b1_nbuf(),
        b1_plen(2, 11, 1) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 11, 1)), 11, b1_pbuf(2, 11, 1)),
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
    lemma_b1_decode_unit(11);
    lemma_b1_k_allreduce();
    lemma_b1_decode_unit(10);
    lemma_b1_k_mlp_part(1);
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_2_unit_11_port_1();
}

/// Plan 2, unit 11: each port's `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_11(p: int)
    requires
        11 < b1_deployment().plans[2].units.len(),
        0 <= p < contract_of(b1_deployment(), 2, 11).inputs.len(),
        !b1_is_kv_window(2, 11, p),
    ensures
        in_stores(b1_deployment(), 2, 11, p) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 11, p), b1_plen(2, 11, p)),
            target: plan_unit(b1_deployment(), 2, 11).binding.inputs[p],
        }),
        contract_of(b1_deployment(), 2, 11).inputs[p].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 11).binding.inputs[p]),
        val_src_ok(b1_deployment(), 2, 11, in_stores(b1_deployment(), 2, 11, p), b1_psrc(2, 11, p)),
        b1_pbuf(2, 11, p).0 < b1_nbuf(),
        b1_plen(2, 11, p) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 11, p)), 11, b1_pbuf(2, 11, p)),
{
    reveal(b1_contract_of);
    lemma_b1_decode_unit(11);
    lemma_b1_k_allreduce();
    if p == 0 {
        lemma_b1_src_plan_2_unit_11_port_0();
    } else if p == 1 {
        lemma_b1_src_plan_2_unit_11_port_1();
    }
}

/// Plan 2, unit 12, port 0: no unit from 12 up to 12 writes `b1_b_ar(0)`.
pub proof fn lemma_b1_quiet_plan_2_unit_12_port_0()
    ensures
        b1_quiet(2, 12, 12, b1_b_ar(0)),
{
    reveal(b1_quiet);
    assert forall|w: int| #![trigger b1_unit_cid(2, w)] 12 <= w < 12 implies b1_avoid(
        b1_unit_cid(2, w),
        0,
        b1_b_ar(0),
    ) && b1_avoid(b1_unit_cid(2, w), 1, b1_b_ar(0)) by {
        assert(false);
    }
}

/// Plan 2, unit 12, port 0: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_12_port_0()
    requires
        12 < b1_deployment().plans[2].units.len(),
    ensures
        0 < contract_of(b1_deployment(), 2, 12).inputs.len(),
        in_stores(b1_deployment(), 2, 12, 0) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 12, 0), b1_plen(2, 12, 0)),
            target: plan_unit(b1_deployment(), 2, 12).binding.inputs[0],
        }),
        contract_of(b1_deployment(), 2, 12).inputs[0].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 12).binding.inputs[0]),
        val_src_ok(b1_deployment(), 2, 12, in_stores(b1_deployment(), 2, 12, 0), b1_psrc(2, 12, 0)),
        b1_pbuf(2, 12, 0).0 < b1_nbuf(),
        b1_plen(2, 12, 0) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 12, 0)), 12, b1_pbuf(2, 12, 0)),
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
    lemma_b1_decode_unit(12);
    lemma_b1_k_logits();
    lemma_b1_decode_unit(11);
    lemma_b1_k_allreduce();
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_2_unit_12_port_0();
}

/// Plan 2, unit 12, port 1: no unit from 0 up to 12 writes `b1_b_w_head(0)`.
pub proof fn lemma_b1_quiet_plan_2_unit_12_port_1()
    ensures
        b1_quiet(2, 0, 12, b1_b_w_head(0)),
{
    reveal(b1_wbuf);
    reveal(b1_quiet);
    assert(b1_avoid(b1_unit_cid(2, 0), 0, b1_b_w_head(0)) && b1_avoid(
        b1_unit_cid(2, 0),
        1,
        b1_b_w_head(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 1), 0, b1_b_w_head(0)) && b1_avoid(
        b1_unit_cid(2, 1),
        1,
        b1_b_w_head(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 2), 0, b1_b_w_head(0)) && b1_avoid(
        b1_unit_cid(2, 2),
        1,
        b1_b_w_head(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 3), 0, b1_b_w_head(0)) && b1_avoid(
        b1_unit_cid(2, 3),
        1,
        b1_b_w_head(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 4), 0, b1_b_w_head(0)) && b1_avoid(
        b1_unit_cid(2, 4),
        1,
        b1_b_w_head(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 5), 0, b1_b_w_head(0)) && b1_avoid(
        b1_unit_cid(2, 5),
        1,
        b1_b_w_head(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 6), 0, b1_b_w_head(0)) && b1_avoid(
        b1_unit_cid(2, 6),
        1,
        b1_b_w_head(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 7), 0, b1_b_w_head(0)) && b1_avoid(
        b1_unit_cid(2, 7),
        1,
        b1_b_w_head(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 8), 0, b1_b_w_head(0)) && b1_avoid(
        b1_unit_cid(2, 8),
        1,
        b1_b_w_head(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 9), 0, b1_b_w_head(0)) && b1_avoid(
        b1_unit_cid(2, 9),
        1,
        b1_b_w_head(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 10), 0, b1_b_w_head(0)) && b1_avoid(
        b1_unit_cid(2, 10),
        1,
        b1_b_w_head(0),
    ));
    assert(b1_avoid(b1_unit_cid(2, 11), 0, b1_b_w_head(0)) && b1_avoid(
        b1_unit_cid(2, 11),
        1,
        b1_b_w_head(0),
    ));
    assert forall|w: int| #![trigger b1_unit_cid(2, w)] 0 <= w < 12 implies b1_avoid(
        b1_unit_cid(2, w),
        0,
        b1_b_w_head(0),
    ) && b1_avoid(b1_unit_cid(2, w), 1, b1_b_w_head(0)) by {
        assert(w == 0 || w == 1 || w == 2 || w == 3 || w == 4 || w == 5 || w == 6 || w == 7 || w
            == 8 || w == 9 || w == 10 || w == 11);
    }
}

/// Plan 2, unit 12, port 1: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_12_port_1()
    requires
        12 < b1_deployment().plans[2].units.len(),
    ensures
        1 < contract_of(b1_deployment(), 2, 12).inputs.len(),
        in_stores(b1_deployment(), 2, 12, 1) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 12, 1), b1_plen(2, 12, 1)),
            target: plan_unit(b1_deployment(), 2, 12).binding.inputs[1],
        }),
        contract_of(b1_deployment(), 2, 12).inputs[1].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 12).binding.inputs[1]),
        val_src_ok(b1_deployment(), 2, 12, in_stores(b1_deployment(), 2, 12, 1), b1_psrc(2, 12, 1)),
        b1_pbuf(2, 12, 1).0 < b1_nbuf(),
        b1_plen(2, 12, 1) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 12, 1)), 12, b1_pbuf(2, 12, 1)),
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
    lemma_b1_decode_unit(12);
    lemma_b1_k_logits();
    lemma_b1_entry_plan_2_fact_7();
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_2_unit_12_port_1();
}

/// Plan 2, unit 12: each port's `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_12(p: int)
    requires
        12 < b1_deployment().plans[2].units.len(),
        0 <= p < contract_of(b1_deployment(), 2, 12).inputs.len(),
        !b1_is_kv_window(2, 12, p),
    ensures
        in_stores(b1_deployment(), 2, 12, p) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 12, p), b1_plen(2, 12, p)),
            target: plan_unit(b1_deployment(), 2, 12).binding.inputs[p],
        }),
        contract_of(b1_deployment(), 2, 12).inputs[p].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 12).binding.inputs[p]),
        val_src_ok(b1_deployment(), 2, 12, in_stores(b1_deployment(), 2, 12, p), b1_psrc(2, 12, p)),
        b1_pbuf(2, 12, p).0 < b1_nbuf(),
        b1_plen(2, 12, p) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 12, p)), 12, b1_pbuf(2, 12, p)),
{
    reveal(b1_contract_of);
    lemma_b1_decode_unit(12);
    lemma_b1_k_logits();
    if p == 0 {
        lemma_b1_src_plan_2_unit_12_port_0();
    } else if p == 1 {
        lemma_b1_src_plan_2_unit_12_port_1();
    }
}

/// Plan 2, unit 13, port 0: no unit from 13 up to 13 writes `b1_b_log(0)`.
pub proof fn lemma_b1_quiet_plan_2_unit_13_port_0()
    ensures
        b1_quiet(2, 13, 13, b1_b_log(0)),
{
    reveal(b1_quiet);
    assert forall|w: int| #![trigger b1_unit_cid(2, w)] 13 <= w < 13 implies b1_avoid(
        b1_unit_cid(2, w),
        0,
        b1_b_log(0),
    ) && b1_avoid(b1_unit_cid(2, w), 1, b1_b_log(0)) by {
        assert(false);
    }
}

/// Plan 2, unit 13, port 0: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_13_port_0()
    requires
        13 < b1_deployment().plans[2].units.len(),
    ensures
        0 < contract_of(b1_deployment(), 2, 13).inputs.len(),
        in_stores(b1_deployment(), 2, 13, 0) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 13, 0), b1_plen(2, 13, 0)),
            target: plan_unit(b1_deployment(), 2, 13).binding.inputs[0],
        }),
        contract_of(b1_deployment(), 2, 13).inputs[0].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 13).binding.inputs[0]),
        val_src_ok(b1_deployment(), 2, 13, in_stores(b1_deployment(), 2, 13, 0), b1_psrc(2, 13, 0)),
        b1_pbuf(2, 13, 0).0 < b1_nbuf(),
        b1_plen(2, 13, 0) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 13, 0)), 13, b1_pbuf(2, 13, 0)),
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
    lemma_b1_decode_unit(13);
    lemma_b1_k_next();
    lemma_b1_decode_unit(12);
    lemma_b1_k_logits();
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_2_unit_13_port_0();
}

/// Plan 2, unit 13: each port's `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_13(p: int)
    requires
        13 < b1_deployment().plans[2].units.len(),
        0 <= p < contract_of(b1_deployment(), 2, 13).inputs.len(),
        !b1_is_kv_window(2, 13, p),
    ensures
        in_stores(b1_deployment(), 2, 13, p) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 13, p), b1_plen(2, 13, p)),
            target: plan_unit(b1_deployment(), 2, 13).binding.inputs[p],
        }),
        contract_of(b1_deployment(), 2, 13).inputs[p].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 13).binding.inputs[p]),
        val_src_ok(b1_deployment(), 2, 13, in_stores(b1_deployment(), 2, 13, p), b1_psrc(2, 13, p)),
        b1_pbuf(2, 13, p).0 < b1_nbuf(),
        b1_plen(2, 13, p) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 13, p)), 13, b1_pbuf(2, 13, p)),
{
    reveal(b1_contract_of);
    lemma_b1_decode_unit(13);
    lemma_b1_k_next();
    if p == 0 {
        lemma_b1_src_plan_2_unit_13_port_0();
    }
}

/// Plan 2, unit 14, port 0: no unit from 14 up to 14 writes `b1_b_next(0)`.
pub proof fn lemma_b1_quiet_plan_2_unit_14_port_0()
    ensures
        b1_quiet(2, 14, 14, b1_b_next(0)),
{
    reveal(b1_quiet);
    assert forall|w: int| #![trigger b1_unit_cid(2, w)] 14 <= w < 14 implies b1_avoid(
        b1_unit_cid(2, w),
        0,
        b1_b_next(0),
    ) && b1_avoid(b1_unit_cid(2, w), 1, b1_b_next(0)) by {
        assert(false);
    }
}

/// Plan 2, unit 14, port 0: its `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_14_port_0()
    requires
        14 < b1_deployment().plans[2].units.len(),
    ensures
        0 < contract_of(b1_deployment(), 2, 14).inputs.len(),
        in_stores(b1_deployment(), 2, 14, 0) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 14, 0), b1_plen(2, 14, 0)),
            target: plan_unit(b1_deployment(), 2, 14).binding.inputs[0],
        }),
        contract_of(b1_deployment(), 2, 14).inputs[0].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 14).binding.inputs[0]),
        val_src_ok(b1_deployment(), 2, 14, in_stores(b1_deployment(), 2, 14, 0), b1_psrc(2, 14, 0)),
        b1_pbuf(2, 14, 0).0 < b1_nbuf(),
        b1_plen(2, 14, 0) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 14, 0)), 14, b1_pbuf(2, 14, 0)),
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
    lemma_b1_decode_unit(14);
    lemma_b1_k_readback();
    lemma_b1_decode_unit(13);
    lemma_b1_k_next();
    lemma_b1_wordless_all();
    lemma_b1_quiet_plan_2_unit_14_port_0();
}

/// Plan 2, unit 14: each port's `Stores`, word-free target, verbatim source and quiet units.
pub proof fn lemma_b1_src_plan_2_unit_14(p: int)
    requires
        14 < b1_deployment().plans[2].units.len(),
        0 <= p < contract_of(b1_deployment(), 2, 14).inputs.len(),
        !b1_is_kv_window(2, 14, p),
    ensures
        in_stores(b1_deployment(), 2, 14, p) == (MemAssert::Stores {
            view: b1_v_vec(b1_pbuf(2, 14, p), b1_plen(2, 14, p)),
            target: plan_unit(b1_deployment(), 2, 14).binding.inputs[p],
        }),
        contract_of(b1_deployment(), 2, 14).inputs[p].zero.len() == 0,
        b1_wordless(plan_unit(b1_deployment(), 2, 14).binding.inputs[p]),
        val_src_ok(b1_deployment(), 2, 14, in_stores(b1_deployment(), 2, 14, p), b1_psrc(2, 14, p)),
        b1_pbuf(2, 14, p).0 < b1_nbuf(),
        b1_plen(2, 14, p) <= 4,
        b1_quiet(2, src_lo(b1_psrc(2, 14, p)), 14, b1_pbuf(2, 14, p)),
{
    reveal(b1_contract_of);
    lemma_b1_decode_unit(14);
    lemma_b1_k_readback();
    if p == 0 {
        lemma_b1_src_plan_2_unit_14_port_0();
    }
}

/// Entry fact 0 of plan 1.
pub proof fn lemma_b1_entry_plan_1_fact_0()
    ensures
        0 < b1_deployment().plans[1].entry.len(),
        b1_deployment().plans[1].entry[0] == b1_stores(b1_v_tok(0, 2), b1_t_cur(b1_n_tok())),
{
    lemma_b1_decode_plan();
}

/// Entry fact 1 of plan 1.
pub proof fn lemma_b1_entry_plan_1_fact_1()
    ensures
        1 < b1_deployment().plans[1].entry.len(),
        b1_deployment().plans[1].entry[1] == b1_stores(b1_v_w_norm(0, 2), b1_t_load(b1_n_w_norm())),
{
    lemma_b1_decode_plan();
}

/// Entry fact 2 of plan 1.
pub proof fn lemma_b1_entry_plan_1_fact_2()
    ensures
        2 < b1_deployment().plans[1].entry.len(),
        b1_deployment().plans[1].entry[2] == b1_stores(b1_v_w_attn(0, 4), b1_t_load(b1_n_w_attn())),
{
    lemma_b1_decode_plan();
}

/// Entry fact 0 of plan 2.
pub proof fn lemma_b1_entry_plan_2_fact_0()
    ensures
        0 < b1_deployment().plans[2].entry.len(),
        b1_deployment().plans[2].entry[0] == b1_stores(b1_v_tok(0, 2), b1_t_cur(b1_n_tok())),
{
    lemma_b1_decode_plan();
}

/// Entry fact 1 of plan 2.
pub proof fn lemma_b1_entry_plan_2_fact_1()
    ensures
        1 < b1_deployment().plans[2].entry.len(),
        b1_deployment().plans[2].entry[1] == b1_stores(b1_v_tok(1, 2), b1_t_cur(b1_n_tok())),
{
    lemma_b1_decode_plan();
}

/// Entry fact 2 of plan 2.
pub proof fn lemma_b1_entry_plan_2_fact_2()
    ensures
        2 < b1_deployment().plans[2].entry.len(),
        b1_deployment().plans[2].entry[2] == b1_stores(b1_v_w_norm(0, 2), b1_t_load(b1_n_w_norm())),
{
    lemma_b1_decode_plan();
}

/// Entry fact 3 of plan 2.
pub proof fn lemma_b1_entry_plan_2_fact_3()
    ensures
        3 < b1_deployment().plans[2].entry.len(),
        b1_deployment().plans[2].entry[3] == b1_stores(b1_v_w_norm(1, 2), b1_t_load(b1_n_w_norm())),
{
    lemma_b1_decode_plan();
}

/// Entry fact 4 of plan 2.
pub proof fn lemma_b1_entry_plan_2_fact_4()
    ensures
        4 < b1_deployment().plans[2].entry.len(),
        b1_deployment().plans[2].entry[4] == b1_stores(b1_v_w_attn(0, 4), b1_t_load(b1_n_w_attn())),
{
    lemma_b1_decode_plan();
}

/// Entry fact 5 of plan 2.
pub proof fn lemma_b1_entry_plan_2_fact_5()
    ensures
        5 < b1_deployment().plans[2].entry.len(),
        b1_deployment().plans[2].entry[5] == b1_stores(b1_v_w_mlp(0, 4), b1_t_load(b1_n_w_mlp())),
{
    lemma_b1_decode_plan();
}

/// Entry fact 6 of plan 2.
pub proof fn lemma_b1_entry_plan_2_fact_6()
    ensures
        6 < b1_deployment().plans[2].entry.len(),
        b1_deployment().plans[2].entry[6] == b1_stores(b1_v_w_mlp(1, 4), b1_t_load(b1_n_w_mlp())),
{
    lemma_b1_decode_plan();
}

/// Entry fact 7 of plan 2.
pub proof fn lemma_b1_entry_plan_2_fact_7()
    ensures
        7 < b1_deployment().plans[2].entry.len(),
        b1_deployment().plans[2].entry[7] == b1_stores(b1_v_w_head(0, 4), b1_t_load(b1_n_w_head())),
{
    lemma_b1_decode_plan();
}

/// Entry fact 8 of plan 2.
pub proof fn lemma_b1_entry_plan_2_fact_8()
    ensures
        8 < b1_deployment().plans[2].entry.len(),
        b1_deployment().plans[2].entry[8] == b1_stores(b1_v_table(1, 2), b1_t_load(b1_n_table())),
{
    lemma_b1_decode_plan();
}

} // verus!
