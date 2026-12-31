//! `int_facts_sourced` for the miniature (the source half of `reaching_defs_ok`). The miniature has
//! two integer preconditions. The page-table unit needs the prefix's page word to be 0
//! (`b1_prefix_zero`), which its plan's entry states and nothing writes. The page-table range
//! `b1_pt_in_range(0)` is needed by the KV write (prefill unit 2, decode unit 3) and the
//! attention's first launch (decode unit 6). Its source is the page-table unit's first post (unit
//! 0, which runs before each of them), and no event between writes a byte it reads (views_any.rs:
//! every other event writes only its own buffers). The one integer exit fact of every plan is the
//! prefix's page word again, from the plan's entry.
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use crate::layout::*;
use crate::contracts::*;
use crate::contracts_table_copy_head::*;
use crate::chains::*;
use crate::plans::*;
use crate::deployment::*;
use crate::prefix_word::*;
use crate::views_any::*;
use vstd::prelude::*;

verus! {

/// The source of the page-table range: the page-table unit's (unit 0's) only event, its first post.
pub open spec fn b1_range_src() -> IntFactSource {
    IntFactSource::Post(0, 0, 0)
}

/// Where each plan's entry states the prefix's page word.
pub open spec fn b1_prefix_at(q: nat) -> nat {
    if q == 0 {
        6
    } else if q == 1 {
        3
    } else {
        10
    }
}

/// Each plan's entry has the prefix's page word at that place, and its exit has it last.
pub proof fn lemma_b1_prefix_listed(q: nat)
    requires
        q < 3,
    ensures
        b1_deployment().plans.len() == 3,
        b1_prefix_at(q) < b1_deployment().plans[q as int].entry.len(),
        b1_deployment().plans[q as int].entry[b1_prefix_at(q) as int] == b1_prefix_zero(),
        !(b1_prefix_zero() is Stores),
        forall|x: int|
            0 <= x < b1_deployment().plans[q as int].exit.len() ==> (
            #[trigger] b1_deployment().plans[q as int].exit[x]) is Stores
                || b1_deployment().plans[q as int].exit[x] == b1_prefix_zero(),
{
    lemma_b1_deployment();
    lemma_prefix_uses();
    if q == 2 {
        crate::run_ingress::lemma_b1_entries();
    }
}

/// The page-table unit's precondition has its source: the plan's entry, and no writer.
pub proof fn lemma_b1_prefix_found(q: nat, args: Args, u: int, j: int, f: int)
    requires
        q < 3,
        args_ok(b1_deployment(), q, args),
        contract_of(b1_deployment(), q, u).events[j].int_pre[f] == b1_prefix_zero(),
    ensures
        int_fact_sourced(b1_deployment(), q, args, u, j, f),
{
    let (d, s) = (b1_deployment(), IntFactSource::Entry(b1_prefix_at(q)));
    lemma_b1_prefix_listed(q);
    assert(int_fact_source_valid(d, q, u, j, b1_prefix_zero(), s));
    assert forall|u3: int, j3: int|
        plan_event(d, q, u3, j3) && #[trigger] may_run_between(
            d,
            q,
            u3,
            j3,
            u,
            j,
            s,
        ) implies writes_disjoint_from_fact(
        contract_of(d, q, u3).events[j3],
        args,
        b1_prefix_zero(),
    ) by {
        lemma_writes_miss_prefix(q, args, u3, j3);
    }
}

/// The integer exit fact has its source: the plan's entry, and no writer.
pub proof fn lemma_b1_prefix_kept(q: nat, args: Args, x: int)
    requires
        q < 3,
        args_ok(b1_deployment(), q, args),
        0 <= x < b1_deployment().plans[q as int].exit.len(),
        !(b1_deployment().plans[q as int].exit[x] is Stores),
    ensures
        exit_fact_sourced(b1_deployment(), q, args, x),
{
    let (d, s) = (b1_deployment(), IntFactSource::Entry(b1_prefix_at(q)));
    lemma_b1_prefix_listed(q);
    assert(exit_fact_source_valid(d, q, b1_prefix_zero(), s));
    assert forall|u3: int, j3: int| #[trigger]
        plan_event(d, q, u3, j3) implies writes_disjoint_from_fact(
        contract_of(d, q, u3).events[j3],
        args,
        b1_prefix_zero(),
    ) by {
        lemma_writes_miss_prefix(q, args, u3, j3);
    }
    assert(no_writer_after(d, q, args, b1_prefix_zero(), s));
}

/// The events with an integer precondition: the page-table unit, with `b1_prefix_zero()`; and
/// prefill unit 2, decode units 3 and 6, each at event 0, with the one fact `b1_pt_in_range(0)`.
pub proof fn lemma_b1_int_pre_events(q: nat, u: int, j: int, f: int)
    requires
        q < 3,
        plan_event(b1_deployment(), q, u, j),
        0 <= f < contract_of(b1_deployment(), q, u).events[j].int_pre.len(),
    ensures
        q >= 1,
        j == 0,
        f == 0,
        u == 0 || (q == 1 && u == 2) || (q == 2 && (u == 3 || u == 6)),
        contract_of(b1_deployment(), q, u).events[j].int_pre[f] == (if u == 0 {
            b1_prefix_zero()
        } else {
            b1_pt_in_range(0)
        }),
{
    reveal(b1_contract_of);
    reveal(b1_copy);
    lemma_b1_unit_cid(q, u);
    if q == 0 {
        lemma_b1_load_unit(u);
    } else if q == 1 {
        lemma_b1_prefill_unit(u);
    } else {
        lemma_b1_decode_unit(u);
    }
    let c = b1_unit_cid(q, u);
    if c == 0 {
        lemma_b1_k_table();
    } else if c == 1 || c == 2 {
        lemma_b1_k_norm((c - 1) as nat);
    } else if c == 3 {
        lemma_b1_k_kv();
    } else if c == 4 {
        lemma_b1_k_q();
    } else if c == 5 {
        lemma_b1_k_copy_q();
    } else if c == 6 {
        lemma_b1_k_attn();
    } else if c == 7 {
        lemma_b1_k_fused();
    } else if c == 8 {
        lemma_b1_k_copy_act();
    } else if c == 9 || c == 10 {
        lemma_b1_k_mlp_part((c - 9) as nat);
    } else if c == 11 {
        lemma_b1_k_allreduce();
    } else if c == 12 {
        lemma_b1_k_logits();
    } else if c == 13 {
        lemma_b1_k_next();
    } else if c == 14 {
        lemma_b1_k_pt();
    } else if c == 15 {
        lemma_b1_k_readback();
    } else {
        lemma_b1_k_host_read();
    }
}

/// The page-table unit (unit 0 of the prefill and decode plans) posts the range first and runs
/// before every consumer.
pub proof fn lemma_b1_range_src_ok(q: nat, u: int, j: int)
    requires
        (q == 1 && u == 2) || (q == 2 && (u == 3 || u == 6)),
        j == 0,
    ensures
        int_fact_source_valid(b1_deployment(), q, u, j, b1_pt_in_range(0), b1_range_src()),
{
    reveal(b1_contract_of);
    reveal(b1_decode_before);
    let d = b1_deployment();
    lemma_b1_deployment();
    lemma_b1_unit_cid(q, 0);
    lemma_b1_unit_cid(q, u);
    lemma_b1_k_pt();
    assert(contract_of(d, q, 0) == b1_k_pt());
    assert(plan_event(d, q, 0, 0));
    assert(d.plans[q as int].sync.contains((0nat, u as nat)));
    // The page-table unit writes the row its consumer cites: they meet.
    let n = b1_unit_cid(q, u);
    crate::conflicts::lemma_event_count(14);
    crate::conflicts::lemma_event_count(n);
    assert(crate::conflicts::writes_buf(14, 0, b1_b_pt(0))) by {
        reveal(crate::conflicts::writes_buf);
    }
    assert(crate::conflicts::cites_table(n, 0));
    crate::meet::lemma_b1_share_meets(14, 0, n, 0, b1_b_pt(0));
}

/// No event that may run between the page-table unit and a consumer writes the range's bytes.
pub proof fn lemma_b1_range_no_writer(q: nat, args: Args, u: int, j: int)
    requires
        (q == 1 && u == 2) || (q == 2 && (u == 3 || u == 6)),
        j == 0,
        args_ok(b1_deployment(), q, args),
    ensures
        no_writer_between(b1_deployment(), q, args, u, j, b1_pt_in_range(0), b1_range_src()),
{
    reveal(b1_contract_of);
    let d = b1_deployment();
    lemma_b1_deployment();
    assert forall|u3: int, j3: int|
        plan_event(d, q, u3, j3) && #[trigger] may_run_between(
            d,
            q,
            u3,
            j3,
            u,
            j,
            b1_range_src(),
        ) implies writes_disjoint_from_fact(
        contract_of(d, q, u3).events[j3],
        args,
        b1_pt_in_range(0),
    ) by {
        lemma_b1_unit_cid(q, u3);
        if u3 == 0 {
            lemma_b1_k_pt();
            assert(j3 == 0);
        }
        assert(b1_unit_cid(q, u3) != 14);
        lemma_b1_writes_miss_pt(q, args, u3, j3);
    }
}

/// **`int_facts_sourced` for the miniature.**
pub proof fn lemma_b1_reaching_src_ok()
    ensures
        int_facts_sourced(b1_deployment()),
{
    let d = b1_deployment();
    lemma_b1_deployment();
    assert forall|q: nat, args: Args, u: int, j: int, f: int|
        q < d.plans.len() && args_ok(d, q, args) && plan_event(d, q, u, j) && 0 <= f < contract_of(
            d,
            q,
            u,
        ).events[j].int_pre.len() implies #[trigger] int_fact_sourced(d, q, args, u, j, f) by {
        lemma_b1_int_pre_events(q, u, j, f);
        if u == 0 {
            lemma_b1_prefix_found(q, args, u, j, f);
        } else {
            lemma_b1_range_src_ok(q, u, j);
            lemma_b1_range_no_writer(q, args, u, j);
        }
    }
    assert forall|q: nat, args: Args, x: int|
        q < d.plans.len() && args_ok(d, q, args) && 0 <= x < d.plans[q as int].exit.len() && !(
        d.plans[q as int].exit[x] is Stores) implies #[trigger] exit_fact_sourced(
        d,
        q,
        args,
        x,
    ) by {
        lemma_b1_prefix_kept(q, args, x);
    }
}

} // verus!
