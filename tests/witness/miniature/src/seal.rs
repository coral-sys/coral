//! The miniature's plans are closed (`plans_closed`): every contract has at most two events and an
//! event's predecessors are earlier events, so event 0 has none and a predecessor of event 1 has
//! none to pass on; the decode plan's sync is the closed relation `b1_decode_before`, the prefill
//! plan's has no chain of two edges, and the load plan has no edge.
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use crate::chains::*;
use crate::contracts::*;
use crate::contracts_table_copy_head::*;
use crate::deployment::*;
use crate::plans::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- plans_closed
/// An event list of at most two events whose predecessors point back has closed predecessor lists.
pub proof fn lemma_preds_closed_short(es: Seq<AtomicEvent>)
    requires
        es.len() <= 2,
        forall|j: int, p: int|
            0 <= j < es.len() && 0 <= p < es[j].preds.len() ==> (#[trigger] es[j].preds[p]).0 < j,
    ensures
        forall|j: int, p: int, p2: int|
            0 <= j < es.len() && 0 <= p < es[j].preds.len() && 0 <= es[j].preds[p].0 < es.len() && 0
                <= p2 < es[es[j].preds[p].0 as int].preds.len() ==> es[j].preds.contains(
                #[trigger] es[es[j].preds[p].0 as int].preds[p2],
            ),
{
    assert forall|j: int, p: int, p2: int|
        0 <= j < es.len() && 0 <= p < es[j].preds.len() && 0 <= es[j].preds[p].0 < es.len() && 0
            <= p2 < es[es[j].preds[p].0 as int].preds.len() implies es[j].preds.contains(
        #[trigger] es[es[j].preds[p].0 as int].preds[p2],
    ) by {
        let i = es[j].preds[p].0 as int;
        assert(i < j);
        assert(es[i].preds[p2].0 < i);
    }
}

/// The number of body ops of contract `n` of the miniature: none for the two copies, the page-table
/// write, the readback and the host read, two for the fused unit, else one.
pub open spec fn b1_body_len(n: nat) -> nat {
    if n == 5 || n == 8 || n >= 14 {
        0
    } else if n == 7 {
        2
    } else {
        1
    }
}

/// Every contract of the miniature has at most two events, `b1_body_len(n)` body ops and one item.
pub proof fn lemma_b1_contract_shape(n: nat)
    requires
        n < b1_n_contracts(),
    ensures
        b1_contract_of(n).events.len() <= 2,
        b1_contract_of(n).body.len() == b1_body_len(n),
        b1_contract_of(n).items == b1_one(),
{
    reveal(b1_copy);
    reveal(b1_contract_of);
    if n == 0 {
        lemma_b1_k_table();
    } else if n == 1 {
        lemma_b1_k_norm(0);
    } else if n == 2 {
        lemma_b1_k_norm(1);
    } else if n == 3 {
        lemma_b1_k_kv();
    } else if n == 4 {
        lemma_b1_k_q();
    } else if n == 5 {
        lemma_b1_k_copy_q();
    } else if n == 6 {
        lemma_b1_k_attn();
    } else if n == 7 {
        lemma_b1_k_fused();
    } else if n == 8 {
        lemma_b1_k_copy_act();
    } else if n == 9 {
        lemma_b1_k_mlp_part(0);
    } else if n == 10 {
        lemma_b1_k_mlp_part(1);
    } else if n == 11 {
        lemma_b1_k_allreduce();
    } else if n == 12 {
        lemma_b1_k_logits();
    } else if n == 13 {
        lemma_b1_k_next();
    } else if n == 14 {
        lemma_b1_k_pt();
    } else if n == 15 {
        lemma_b1_k_readback();
    } else {
        lemma_b1_k_host_read();
    }
}

/// **`plans_closed` holds on the miniature.**
pub proof fn lemma_b1_plans_closed()
    ensures
        plans_closed(b1_deployment()),
{
    lemma_b1_deployment();
    lemma_b1_decode_sync_closed();
    let d = b1_deployment();
    assert forall|c: ContractId, j: int, p: int, p2: int|
        d.contracts.contains_key(c) && 0 <= j < d.contracts[c].events.len() && 0 <= p
            < d.contracts[c].events[j].preds.len() && 0 <= d.contracts[c].events[j].preds[p].0
            < d.contracts[c].events.len() && 0 <= p2
            < d.contracts[c].events[d.contracts[c].events[j].preds[p].0 as int].preds.len() implies d.contracts[c].events[j].preds.contains(
    #[trigger] d.contracts[c].events[d.contracts[c].events[j].preds[p].0 as int].preds[p2]) by {
        lemma_b1_contract_preds_back(c.0);
        lemma_b1_contract_shape(c.0);
        lemma_preds_closed_short(d.contracts[c].events);
    }
    assert forall|q: int, u1: nat, u2: nat, u3: nat|
        0 <= q < d.plans.len() && #[trigger] d.plans[q].sync.contains((u1, u2))
            && #[trigger] d.plans[q].sync.contains((u2, u3)) implies d.plans[q].sync.contains(
        (u1, u3),
    ) by {
        if q == 1 {
            assert(b1_prefill_before(u1, u2));
            assert(b1_prefill_before(u2, u3));
        } else if q == 2 {
            assert(b1_decode_before(u1, u2));
            assert(b1_decode_before(u2, u3));
            assert(b1_decode_before(u1, u3));
        }
    }
}

} // verus!
