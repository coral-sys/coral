//! `meets_img`: the attention chain (unit 6) and the fused unit (unit 7) of both decode records of
//! the concrete runs meet their contracts: `lemma_b1_w_meets_attn` and `lemma_b1_w_meets_fused`,
//! for the clean run and the overflow run, at every tolerance.
//!
//! The memory facts come from `run_with`'s image lemmas; the argument about values is
//! `meets_run`'s. There is no premise about the run: its memories and body values are fixed there.
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::kernel_contract::*;
use crate::model::*;
use crate::layout::*;
use crate::plans::*;
use crate::chains::*;
use crate::contracts_table_copy_head::*;
use crate::contracts::*;
use crate::meets::*;
use crate::meets_kit::*;
use crate::meets_run::*;
use crate::run::*;
use crate::run_vals::*;
use crate::run_with::*;
use crate::terms::*;
use crate::seal_t1::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Body values
// The run's body values on clean items: the attention output, and the fused unit's sum, which its
// relu keeps.
pub proof fn lemma_b1_w_attn_vals_req1(clean: bool)
    ensures
        b1_run_unit_event(clean, 3, 6).body_values.contains_key((0int, 0int)) && b1_run_unit_event(
            clean,
            3,
            6,
        ).body_values[(0int, 0int)] == seq![9real / 8real, 9real / 8real],
{
    reveal(b1_body0);
    assert(b1_body0(clean, 3, 6) =~= seq![9real / 8real, 9real / 8real]);
}

pub proof fn lemma_b1_w_attn_vals_req0_clean()
    ensures
        b1_run_unit_event(true, 2, 6).body_values.contains_key((0int, 0int)) && b1_run_unit_event(
            true,
            2,
            6,
        ).body_values[(0int, 0int)] == seq![9real / 4real, 9real / 8real],
{
    reveal(b1_body0);
    assert(b1_body0(true, 2, 6) =~= seq![9real / 4real, 9real / 8real]);
}

pub proof fn lemma_b1_w_fused_vals_req1(clean: bool)
    ensures
        b1_run_unit_event(clean, 3, 7).body_values.contains_key((0int, 0int)) && b1_run_unit_event(
            clean,
            3,
            7,
        ).body_values[(0int, 0int)] == seq![13real / 8real, 17real / 8real],
        b1_run_unit_event(clean, 3, 7).body_values.contains_key((0int, 1int)) && b1_run_unit_event(
            clean,
            3,
            7,
        ).body_values[(0int, 1int)] == seq![13real / 8real, 17real / 8real],
{
    reveal(b1_body0);
    assert(b1_body0(clean, 3, 7) =~= seq![13real / 8real, 17real / 8real]);
}

pub proof fn lemma_b1_w_fused_vals_req0_clean()
    ensures
        b1_run_unit_event(true, 2, 7).body_values.contains_key((0int, 0int)) && b1_run_unit_event(
            true,
            2,
            7,
        ).body_values[(0int, 0int)] == seq![13real / 4real, 13real / 8real],
        b1_run_unit_event(true, 2, 7).body_values.contains_key((0int, 1int)) && b1_run_unit_event(
            true,
            2,
            7,
        ).body_values[(0int, 1int)] == seq![13real / 4real, 13real / 8real],
{
    reveal(b1_body0);
    assert(b1_body0(true, 2, 7) =~= seq![13real / 4real, 13real / 8real]);
}

// ---------------------------------------------------------------- Events
/// An event that leaves an image unchanged, loads its read footprint and stores its write extent is
/// safe.
pub proof fn lemma_b1_w_event_same(
    e: AtomicEvent,
    args: Args,
    clean: bool,
    a2: bool,
    a3: bool,
    se: EventExecution,
)
    requires
        e.int_post == Seq::<MemAssert>::empty(),
        se.m0 == b1_img(clean, a2, a3) && se.m1 == se.m0,
        se.loads == views_footprint(se.m0, args, e.reads),
        se.stores == views_write_bytes(se.m0, args, e.writes),
    ensures
        event_ok(e, args, se),
{
    assert forall|x: Addr| #[trigger] se.stores.contains(x) implies se.m1.bytes.contains_key(x) by {
        lemma_b1_img(clean, a2, a3, x);
    }
    lemma_b1_event_ok(e, args, se);
}

/// Before and after every event of units 6 and 7 the memory is the same image: no AllReduce happens
/// there.
pub proof fn lemma_b1_w_mem(clean: bool, k: nat, u: nat, j: nat)
    requires
        k == 2 || k == 3,
        (u == 6 && j < 2) || (u == 7 && j == 0),
    ensures
        b1_run_event(clean, k, u, j).m0 == b1_img(clean, k == 3, false),
        b1_run_event(clean, k, u, j).m1 == b1_img(clean, k == 3, false),
{
    reveal(b1_sidx);
}

/// Units 6 and 7 of a decode record are the attention chain and the fused unit.
pub proof fn lemma_b1_w_contracts(k: nat)
    requires
        k == 2 || k == 3,
    ensures
        b1_unit_contract(k, 6) == b1_k_attn(),
        b1_unit_contract(k, 7) == b1_k_fused(),
{
    reveal(crate::deployment::b1_contract_of);
    lemma_b1_unit_contract(k, 6);
    lemma_b1_unit_contract(k, 7);
}

/// Each event of units 6 and 7 is safe.
pub proof fn lemma_b1_w_unit_event(clean: bool, k: nat, u: nat, j: nat)
    requires
        k == 2 || k == 3,
        (u == 6 && j < 2) || (u == 7 && j == 0),
        b1_unit_contract(k, u).events[j as int].int_post == Seq::<MemAssert>::empty(),
    ensures
        event_ok(b1_unit_contract(k, u).events[j as int], b1_args(k), b1_run_event(clean, k, u, j)),
{
    lemma_b1_w_mem(clean, k, u, j);
    lemma_b1_w_event_same(
        b1_unit_contract(k, u).events[j as int],
        b1_args(k),
        clean,
        k == 3,
        false,
        b1_run_event(clean, k, u, j),
    );
}

/// The attention chain's two events are safe, and it starts and ends at the image.
pub proof fn lemma_b1_w_attn_events(clean: bool, k: nat)
    requires
        k == 2 || k == 3,
    ensures
        b1_events_ok(b1_k_attn(), b1_run_unit_event(clean, k, 6)),
        b1_run_unit_event(clean, k, 6).args == b1_args(k),
        entry(b1_run_unit_event(clean, k, 6)) == b1_img(clean, k == 3, false),
        exit(b1_run_unit_event(clean, k, 6)) == b1_img(clean, k == 3, false),
{
    let (c, ev) = (b1_k_attn(), b1_run_unit_event(clean, k, 6));
    lemma_b1_w_contracts(k);
    lemma_b1_k_attn();
    lemma_b1_w_mem(clean, k, 6, 0);
    lemma_b1_w_unit_event(clean, k, 6, 0);
    lemma_b1_w_mem(clean, k, 6, 1);
    lemma_b1_w_unit_event(clean, k, 6, 1);
    assert(ev.events.len() == 2 && ev.events[0] == b1_run_event(clean, k, 6, 0) && ev.events[1]
        == b1_run_event(clean, k, 6, 1));
    reveal(b1_events_ok);
    assert forall|j: int| 0 <= j < c.events.len() implies event_ok(
        #[trigger] c.events[j],
        ev.args,
        ev.events[j],
    ) by {
        assert(j == 0 || j == 1);
    }
}

/// The fused unit's event is safe, and it starts and ends at the image.
pub proof fn lemma_b1_w_fused_events(clean: bool, k: nat)
    requires
        k == 2 || k == 3,
    ensures
        b1_events_ok(b1_k_fused(), b1_run_unit_event(clean, k, 7)),
        b1_run_unit_event(clean, k, 7).args == b1_args(k),
        entry(b1_run_unit_event(clean, k, 7)) == b1_img(clean, k == 3, false),
        exit(b1_run_unit_event(clean, k, 7)) == b1_img(clean, k == 3, false),
{
    let (c, ev) = (b1_k_fused(), b1_run_unit_event(clean, k, 7));
    lemma_b1_w_contracts(k);
    lemma_b1_k_fused();
    lemma_b1_w_mem(clean, k, 7, 0);
    lemma_b1_w_unit_event(clean, k, 7, 0);
    assert(ev.events.len() == 1 && ev.events[0] == b1_run_event(clean, k, 7, 0));
    reveal(b1_events_ok);
    assert forall|j: int| 0 <= j < c.events.len() implies event_ok(
        #[trigger] c.events[j],
        ev.args,
        ev.events[j],
    ) by {
        assert(j == 0);
    }
}

// ---------------------------------------------------------------- Bytes of the image
/// Both elements of a dense buffer of the image.
pub proof fn lemma_b1_w_vec2(clean: bool, a2: bool, a3: bool, b: BufferId, s: nat, c0: nat, c1: nat)
    requires
        b.0 < b1_nbuf(),
        s < b1_slots(),
        b1_kind(b) != kind_pt() && b1_kind(b) != kind_kv() && b1_kind(b) != kind_status(),
        c0 == b1_val(
            clean,
            b1_done(a2, a3, SlotNo(b1_slot(b, s))),
            b1_kind(b),
            b1_rank(b),
            SlotNo(b1_slot(b, s)),
            0,
        ),
        c1 == b1_val(
            clean,
            b1_done(a2, a3, SlotNo(b1_slot(b, s))),
            b1_kind(b),
            b1_rank(b),
            SlotNo(b1_slot(b, s)),
            1,
        ),
    ensures
        b1_vec2_is(b1_img(clean, a2, a3), s, b, b1_dec(c0), b1_dec(c1)),
{
    reveal(b1_vec2_is);
    lemma_b1_img_dense(clean, a2, a3, b, s, 0);
    lemma_b1_img_dense(clean, a2, a3, b, s, 1);
}

/// Both elements of a KV page of the image.
pub proof fn lemma_b1_w_page2(clean: bool, a2: bool, a3: bool, s: nat, p: nat)
    requires
        s < b1_slots(),
        p < 3,
    ensures
        b1_page2_is(
            b1_img(clean, a2, a3),
            s,
            p as int,
            b1_dec(b1_kv_bits(clean, p, 0)),
            b1_dec(b1_kv_bits(clean, p, 1)),
        ),
{
    reveal(b1_page2_is);
    lemma_b1_img_page(clean, a2, a3, s, p as int, 0);
    lemma_b1_img_page(clean, a2, a3, s, p as int, 1);
}

/// The buffers of the two units are private dense buffers.
pub proof fn lemma_b1_w_buffers(s: nat)
    ensures
        b1_b_q(0).0 < b1_nbuf() && b1_kind(b1_b_q(0)) == kind_q() && b1_rank(b1_b_q(0)) == 0
            && b1_slot(b1_b_q(0), s) == s,
        b1_b_att(0).0 < b1_nbuf() && b1_kind(b1_b_att(0)) == kind_att() && b1_rank(b1_b_att(0)) == 0
            && b1_slot(b1_b_att(0), s) == s,
        b1_b_tok(0).0 < b1_nbuf() && b1_kind(b1_b_tok(0)) == kind_tok() && b1_rank(b1_b_tok(0)) == 0
            && b1_slot(b1_b_tok(0), s) == s,
        b1_b_act(0).0 < b1_nbuf() && b1_kind(b1_b_act(0)) == kind_act() && b1_rank(b1_b_act(0)) == 0
            && b1_slot(b1_b_act(0), s) == s,
{
    lemma_b1_buffers(b1_b_q(0));
    lemma_b1_buffers(b1_b_att(0));
    lemma_b1_buffers(b1_b_tok(0));
    lemma_b1_buffers(b1_b_act(0));
}

/// The query of a decode step, in the image.
pub proof fn lemma_b1_w_q(clean: bool, a2: bool, k: nat)
    requires
        k == 2 || k == 3,
    ensures
        b1_vec2_is(
            b1_img(clean, a2, false),
            k,
            b1_b_q(0),
            b1_dec(b1_q_bits(clean, k, 0)),
            b1_dec(b1_q_bits(clean, k, 1)),
        ),
{
    reveal(b1_val);
    lemma_b1_w_buffers(k);
    lemma_b1_w_vec2(clean, a2, false, b1_b_q(0), k, b1_q_bits(clean, k, 0), b1_q_bits(clean, k, 1));
}

/// The attention output of a decode step, in the image.
pub proof fn lemma_b1_w_att(clean: bool, a2: bool, k: nat)
    requires
        k == 2 || k == 3,
    ensures
        b1_vec2_is(
            b1_img(clean, a2, false),
            k,
            b1_b_att(0),
            b1_dec(b1_att_bits(clean, k, 0)),
            b1_dec(b1_att_bits(clean, k, 1)),
        ),
{
    reveal(b1_val);
    lemma_b1_w_buffers(k);
    lemma_b1_w_vec2(
        clean,
        a2,
        false,
        b1_b_att(0),
        k,
        b1_att_bits(clean, k, 0),
        b1_att_bits(clean, k, 1),
    );
}

/// The token of a decode step, in the image.
pub proof fn lemma_b1_w_tok(clean: bool, a2: bool, k: nat)
    requires
        k == 2 || k == 3,
    ensures
        b1_vec2_is(
            b1_img(clean, a2, false),
            k,
            b1_b_tok(0),
            b1_dec(b1_tok_bits(clean, k, 0)),
            b1_dec(b1_tok_bits(clean, k, 1)),
        ),
{
    reveal(b1_val);
    lemma_b1_w_buffers(k);
    lemma_b1_w_vec2(
        clean,
        a2,
        false,
        b1_b_tok(0),
        k,
        b1_tok_bits(clean, k, 0),
        b1_tok_bits(clean, k, 1),
    );
}

/// The fused output of a decode step, in the image.
pub proof fn lemma_b1_w_act(clean: bool, a2: bool, k: nat)
    requires
        k == 2 || k == 3,
    ensures
        b1_vec2_is(
            b1_img(clean, a2, false),
            k,
            b1_b_act(0),
            b1_dec(b1_act_bits(clean, k, 0)),
            b1_dec(b1_act_bits(clean, k, 1)),
        ),
{
    reveal(b1_val);
    lemma_b1_w_buffers(k);
    lemma_b1_w_vec2(
        clean,
        a2,
        false,
        b1_b_act(0),
        k,
        b1_act_bits(clean, k, 0),
        b1_act_bits(clean, k, 1),
    );
}

/// What the images' patterns decode to, step 3 (request 1).
pub proof fn lemma_b1_w_dec_req1(clean: bool)
    ensures
        !b1_faulted(clean, 3),
        b1_dec(b1_tok_bits(clean, 3, 0)) == b1_fin(1real / 2real) && b1_dec(
            b1_tok_bits(clean, 3, 1),
        ) == b1_fin(1real),
        b1_dec(b1_q_bits(clean, 3, 0)) == b1_fin(1real / 2real) && b1_dec(b1_q_bits(clean, 3, 1))
            == b1_fin(1real / 2real),
        b1_dec(b1_kv_bits(clean, 0, 0)) == b1_fin(1real) && b1_dec(b1_kv_bits(clean, 0, 1))
            == b1_fin(1real / 2real),
        b1_dec(b1_kv_bits(clean, 2, 0)) == b1_fin(1real / 2real) && b1_dec(b1_kv_bits(clean, 2, 1))
            == b1_fin(1real),
        b1_dec(b1_att_bits(clean, 3, 0)) == b1_fin(9real / 8real) && b1_dec(
            b1_att_bits(clean, 3, 1),
        ) == b1_fin(9real / 8real),
        b1_dec(b1_act_bits(clean, 3, 0)) == b1_fin(13real / 8real) && b1_dec(
            b1_act_bits(clean, 3, 1),
        ) == b1_fin(17real / 8real),
{
    reveal(b1_act_bits);
    reveal(b1_att_bits);
    reveal(b1_q_bits);
    reveal(b1_tok_bits);
    lemma_b1_dec_small();
}

/// The same for request 0 in the clean run (step 2).
pub proof fn lemma_b1_w_dec_req0_clean()
    ensures
        !b1_faulted(true, 2),
        b1_dec(b1_tok_bits(true, 2, 0)) == b1_fin(1real) && b1_dec(b1_tok_bits(true, 2, 1))
            == b1_fin(1real / 2real),
        b1_dec(b1_q_bits(true, 2, 0)) == b1_fin(1real) && b1_dec(b1_q_bits(true, 2, 1)) == b1_fin(
            1real / 4real,
        ),
        b1_dec(b1_kv_bits(true, 0, 0)) == b1_fin(1real) && b1_dec(b1_kv_bits(true, 0, 1)) == b1_fin(
            1real / 2real,
        ),
        b1_dec(b1_kv_bits(true, 1, 0)) == b1_fin(1real) && b1_dec(b1_kv_bits(true, 1, 1)) == b1_fin(
            1real / 2real,
        ),
        b1_dec(b1_att_bits(true, 2, 0)) == b1_fin(9real / 4real) && b1_dec(b1_att_bits(true, 2, 1))
            == b1_fin(9real / 8real),
        b1_dec(b1_act_bits(true, 2, 0)) == b1_fin(13real / 4real) && b1_dec(b1_act_bits(true, 2, 1))
            == b1_fin(13real / 8real),
{
    reveal(b1_act_bits);
    reveal(b1_att_bits);
    reveal(b1_q_bits);
    reveal(b1_tok_bits);
    lemma_b1_dec_small();
}

/// The same for request 0 in the overflow run (step 2).
pub proof fn lemma_b1_w_dec_req0_over()
    ensures
        b1_faulted(false, 2),
        b1_dec(b1_tok_bits(false, 2, 0)) == b1_fin(147573952589676412928real) && b1_dec(
            b1_tok_bits(false, 2, 1),
        ) == b1_fin(1real),
        b1_dec(b1_q_bits(false, 2, 0)) == b1_fin(147573952589676412928real) && b1_dec(
            b1_q_bits(false, 2, 1),
        ) == b1_fin(1real / 2real),
        b1_dec(b1_kv_bits(false, 0, 0)) == b1_fin(1real) && b1_dec(b1_kv_bits(false, 0, 1))
            == b1_fin(1real / 2real),
        b1_dec(b1_kv_bits(false, 1, 0)) == b1_fin(147573952589676412928real) && b1_dec(
            b1_kv_bits(false, 1, 1),
        ) == b1_fin(1real),
        b1_dec(b1_att_bits(false, 2, 0)) == Scalar::NonFinite && b1_dec(b1_att_bits(false, 2, 1))
            == Scalar::NonFinite,
        b1_dec(b1_act_bits(false, 2, 0)) == Scalar::NonFinite && b1_dec(b1_act_bits(false, 2, 1))
            == Scalar::NonFinite,
{
    reveal(b1_act_bits);
    reveal(b1_att_bits);
    reveal(b1_q_bits);
    reveal(b1_tok_bits);
    lemma_b1_dec_small();
    lemma_b1_dec_2p67();
}

// ---------------------------------------------------------------- Unit 6
/// The window of a decode step in the image: the page-table row, the prefix page and the step's own
/// page.
pub proof fn lemma_b1_w_window(clean: bool, a2: bool, k: nat)
    requires
        k == 2 || k == 3,
    ensures
        b1_pt_word_stored(b1_img(clean, a2, false), 0, k, 0) && b1_pt_word_stored(
            b1_img(clean, a2, false),
            0,
            k,
            1,
        ),
        b1_page2_is(
            b1_img(clean, a2, false),
            k,
            b1_pt_page(k, 0),
            b1_dec(b1_kv_bits(clean, 0, 0)),
            b1_dec(b1_kv_bits(clean, 0, 1)),
        ),
        b1_page2_is(
            b1_img(clean, a2, false),
            k,
            b1_pt_page(k, 1),
            b1_dec(b1_kv_bits(clean, (k - 1) as nat, 0)),
            b1_dec(b1_kv_bits(clean, (k - 1) as nat, 1)),
        ),
{
    lemma_b1_w_page2(clean, a2, false, k, 0);
    lemma_b1_w_page2(clean, a2, false, k, (k - 1) as nat);
    lemma_b1_img_pt_word(clean, a2, false, k, 0);
    lemma_b1_img_pt_word(clean, a2, false, k, 1);
}

/// The attention chain's memories hold the image's table values.
pub proof fn lemma_b1_w_attn_facts(clean: bool, k: nat)
    requires
        k == 2 || k == 3,
    ensures
        b1_run_attn(
            b1_run_unit_event(clean, k, 6),
            k,
            (b1_dec(b1_q_bits(clean, k, 0)), b1_dec(b1_q_bits(clean, k, 1))),
            (b1_dec(b1_kv_bits(clean, 0, 0)), b1_dec(b1_kv_bits(clean, 0, 1))),
            (
                b1_dec(b1_kv_bits(clean, (k - 1) as nat, 0)),
                b1_dec(b1_kv_bits(clean, (k - 1) as nat, 1)),
            ),
            (b1_dec(b1_att_bits(clean, k, 0)), b1_dec(b1_att_bits(clean, k, 1))),
        ),
{
    hide(b1_run_unit_event);
    let a2 = k == 3;
    lemma_b1_w_attn_events(clean, k);
    lemma_b1_w_q(clean, a2, k);
    lemma_b1_w_att(clean, a2, k);
    lemma_b1_w_window(clean, a2, k);
    reveal(b1_run_attn);
}

/// Unit 6 for request 1 (step 3).
pub proof fn lemma_b1_w_attn_req1(eps: real, clean: bool)
    requires
        eps >= 0real,
    ensures
        meets(b1_k_attn(), b1_sem(eps), b1_run_unit_event(clean, 3, 6)),
        !item_faulted(b1_codecs(), b1_k_attn(), b1_run_unit_event(clean, 3, 6), 0),
{
    hide(meets);
    hide(item_faulted);
    hide(b1_run_unit_event);
    hide(b1_dec);
    hide(b1_kv_bits);
    let ev = b1_run_unit_event(clean, 3, 6);
    lemma_b1_w_attn_facts(clean, 3);
    lemma_b1_w_attn_vals_req1(clean);
    lemma_b1_w_dec_req1(clean);
    lemma_b1_run_attn_req1(eps, ev);
}

/// Unit 6 for request 0 in the clean run.
pub proof fn lemma_b1_w_attn_req0_clean(eps: real)
    requires
        eps >= 0real,
    ensures
        meets(b1_k_attn(), b1_sem(eps), b1_run_unit_event(true, 2, 6)),
        !item_faulted(b1_codecs(), b1_k_attn(), b1_run_unit_event(true, 2, 6), 0),
{
    hide(meets);
    hide(item_faulted);
    hide(b1_run_unit_event);
    hide(b1_dec);
    hide(b1_kv_bits);
    let ev = b1_run_unit_event(true, 2, 6);
    lemma_b1_w_attn_facts(true, 2);
    lemma_b1_w_attn_vals_req0_clean();
    lemma_b1_w_dec_req0_clean();
    lemma_b1_run_attn_req0_clean(eps, ev);
}

/// Unit 6 for request 0 in the overflow run.
pub proof fn lemma_b1_w_attn_req0_over(eps: real)
    ensures
        meets(b1_k_attn(), b1_sem(eps), b1_run_unit_event(false, 2, 6)),
        item_faulted(b1_codecs(), b1_k_attn(), b1_run_unit_event(false, 2, 6), 0),
{
    hide(meets);
    hide(item_faulted);
    hide(b1_run_unit_event);
    hide(b1_dec);
    hide(b1_kv_bits);
    let ev = b1_run_unit_event(false, 2, 6);
    lemma_b1_w_attn_facts(false, 2);
    lemma_b1_w_dec_req0_over();
    lemma_b1_run_attn_req0_over(eps, ev, Scalar::NonFinite);
}

/// The attention chain of both decode records meets its contract, in both runs; it faults exactly
/// on request 0 of the overflow run.
pub proof fn lemma_b1_w_meets_attn(eps: real, clean: bool, k: nat)
    requires
        eps >= 0real,
        k == 2 || k == 3,
    ensures
        meets(b1_unit_contract(k, 6), b1_sem(eps), b1_run_unit_event(clean, k, 6)),
        item_faulted(b1_codecs(), b1_unit_contract(k, 6), b1_run_unit_event(clean, k, 6), 0)
            == b1_faulted(clean, k),
{
    lemma_b1_w_contracts(k);
    if k == 3 {
        lemma_b1_w_attn_req1(eps, clean);
    } else if clean {
        lemma_b1_w_attn_req0_clean(eps);
    } else {
        lemma_b1_w_attn_req0_over(eps);
    }
}

// ---------------------------------------------------------------- Unit 7
/// The fused unit's memories hold the image's table values.
pub proof fn lemma_b1_w_fused_facts(clean: bool, k: nat)
    requires
        k == 2 || k == 3,
    ensures
        b1_run_fused(
            b1_run_unit_event(clean, k, 7),
            k,
            (b1_dec(b1_tok_bits(clean, k, 0)), b1_dec(b1_tok_bits(clean, k, 1))),
            (b1_dec(b1_att_bits(clean, k, 0)), b1_dec(b1_att_bits(clean, k, 1))),
            (b1_dec(b1_act_bits(clean, k, 0)), b1_dec(b1_act_bits(clean, k, 1))),
        ),
{
    let a2 = k == 3;
    lemma_b1_w_fused_events(clean, k);
    lemma_b1_w_tok(clean, a2, k);
    lemma_b1_w_att(clean, a2, k);
    lemma_b1_w_act(clean, a2, k);
    reveal(b1_run_fused);
}

/// Unit 7 for request 1 (step 3).
pub proof fn lemma_b1_w_fused_req1(eps: real, clean: bool)
    requires
        eps >= 0real,
    ensures
        meets(b1_k_fused(), b1_sem(eps), b1_run_unit_event(clean, 3, 7)),
        !item_faulted(b1_codecs(), b1_k_fused(), b1_run_unit_event(clean, 3, 7), 0),
{
    hide(meets);
    hide(item_faulted);
    hide(b1_run_unit_event);
    hide(b1_dec);
    let ev = b1_run_unit_event(clean, 3, 7);
    lemma_b1_w_fused_facts(clean, 3);
    lemma_b1_w_fused_vals_req1(clean);
    lemma_b1_w_dec_req1(clean);
    lemma_b1_run_fused_req1(eps, ev);
}

/// Unit 7 for request 0 in the clean run.
pub proof fn lemma_b1_w_fused_req0_clean(eps: real)
    requires
        eps >= 0real,
    ensures
        meets(b1_k_fused(), b1_sem(eps), b1_run_unit_event(true, 2, 7)),
        !item_faulted(b1_codecs(), b1_k_fused(), b1_run_unit_event(true, 2, 7), 0),
{
    hide(meets);
    hide(item_faulted);
    hide(b1_run_unit_event);
    hide(b1_dec);
    let ev = b1_run_unit_event(true, 2, 7);
    lemma_b1_w_fused_facts(true, 2);
    lemma_b1_w_fused_vals_req0_clean();
    lemma_b1_w_dec_req0_clean();
    lemma_b1_run_fused_req0_clean(eps, ev);
}

/// Unit 7 for request 0 in the overflow run.
pub proof fn lemma_b1_w_fused_req0_over(eps: real)
    ensures
        meets(b1_k_fused(), b1_sem(eps), b1_run_unit_event(false, 2, 7)),
        item_faulted(b1_codecs(), b1_k_fused(), b1_run_unit_event(false, 2, 7), 0),
{
    hide(meets);
    hide(item_faulted);
    hide(b1_run_unit_event);
    hide(b1_dec);
    let ev = b1_run_unit_event(false, 2, 7);
    lemma_b1_w_fused_facts(false, 2);
    lemma_b1_w_dec_req0_over();
    let n = Scalar::NonFinite;
    lemma_b1_run_fused_req0_over(
        eps,
        ev,
        (b1_fin(147573952589676412928real), b1_fin(1real)),
        n,
        (n, n),
    );
}

/// The fused unit of both decode records meets its contract, in both runs; it faults exactly on
/// request 0 of the overflow run.
pub proof fn lemma_b1_w_meets_fused(eps: real, clean: bool, k: nat)
    requires
        eps >= 0real,
        k == 2 || k == 3,
    ensures
        meets(b1_unit_contract(k, 7), b1_sem(eps), b1_run_unit_event(clean, k, 7)),
        item_faulted(b1_codecs(), b1_unit_contract(k, 7), b1_run_unit_event(clean, k, 7), 0)
            == b1_faulted(clean, k),
{
    lemma_b1_w_contracts(k);
    if k == 3 {
        lemma_b1_w_fused_req1(eps, clean);
    } else if clean {
        lemma_b1_w_fused_req0_clean(eps);
    } else {
        lemma_b1_w_fused_req0_over(eps);
    }
}

} // verus!
