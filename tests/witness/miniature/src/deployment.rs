//! `deployment`: the assembled two-GPU deployment: the reference graph and the certificate
//! (`model`), the 17 contracts (`contracts`, `chains`, `contracts_table_copy_head`), the three
//! plans (`plans`) with their entry and exit facts and argument frames. The policy and the law
//! environment travel separately (`SemanticsEnv`, `b1_pe`). Plan 0 is the load step (step 0: the
//! weights and the table), plan 1 the prefill (step 1, the shared prefix), plan 2 the decode (steps
//! 2 and 3).
//!
//! Entry facts. A step's entry holds only ingress facts and facts carried from an earlier step's
//! exit (`runtime_ok`). The load step's entry is the weights (ingress) and the prefix's page word;
//! its exit adds the table. The prefill carries the two weights that rank 0 reads, and the decode
//! every weight and the table, all at the load key `(-1, 0)`. The decode also carries the prefix KV
//! page (key `(0, 0)`, the prefill step) at the constant page 0. Tokens are ingress at steps 1, 2
//! and 3. The decode's exit stores `next`.
use coral_spec::model::graph::*;
use coral_spec::model::eval::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::{operand_within, operands_within, plan_runs, run_can_call};
#[cfg(verus_keep_ghost)]
use crate::terms::{lin, aff};
use crate::model::*;
use crate::layout::*;
use crate::contracts::*;
use crate::chains::*;
use crate::contracts_table_copy_head::*;
use crate::plans::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Contracts
pub open spec fn b1_n_contracts() -> nat {
    17
}

/// Contract `n` (the table in `contracts`' header).
#[verifier::opaque]
pub open spec fn b1_contract_of(n: nat) -> KernelContract {
    if n == 0 {
        b1_k_table()
    } else if n == 1 {
        b1_k_norm(0)
    } else if n == 2 {
        b1_k_norm(1)
    } else if n == 3 {
        b1_k_kv()
    } else if n == 4 {
        b1_k_q()
    } else if n == 5 {
        b1_k_copy_q()
    } else if n == 6 {
        b1_k_attn()
    } else if n == 7 {
        b1_k_fused()
    } else if n == 8 {
        b1_k_copy_act()
    } else if n == 9 {
        b1_k_mlp_part(0)
    } else if n == 10 {
        b1_k_mlp_part(1)
    } else if n == 11 {
        b1_k_allreduce()
    } else if n == 12 {
        b1_k_logits()
    } else if n == 13 {
        b1_k_next()
    } else if n == 14 {
        b1_k_pt()
    } else if n == 15 {
        b1_k_readback()
    } else {
        b1_k_host_read()
    }
}

pub open spec fn b1_contracts() -> IMap<ContractId, KernelContract> {
    IMap::new(|c: ContractId| c.0 < b1_n_contracts(), |c: ContractId| b1_contract_of(c.0))
}

// ---------------------------------------------------------------- Entry and exit facts
/// `Stores { view, target }`.
pub open spec fn b1_stores(view: View, target: TargetName) -> MemAssert {
    MemAssert::Stores { view, target }
}

/// The weights, each on every rank that reads it, at the load key.
pub open spec fn b1_weight_facts() -> Seq<MemAssert> {
    seq![
        b1_stores(b1_v_w_norm(0, 2), b1_t_load(b1_n_w_norm())),
        b1_stores(b1_v_w_norm(1, 2), b1_t_load(b1_n_w_norm())),
        b1_stores(b1_v_w_attn(0, 4), b1_t_load(b1_n_w_attn())),
        b1_stores(b1_v_w_mlp(0, 4), b1_t_load(b1_n_w_mlp())),
        b1_stores(b1_v_w_mlp(1, 4), b1_t_load(b1_n_w_mlp())),
        b1_stores(b1_v_w_head(0, 4), b1_t_load(b1_n_w_head())),
    ]
}

/// The table on rank 1, at the load key.
pub open spec fn b1_table_fact() -> MemAssert {
    b1_stores(b1_v_table(1, 2), b1_t_load(b1_n_table()))
}

/// The load step's entry: every weight (ingress), then one integer fact the host establishes before
/// the first record: the prefix's page word is 0 (`startup_ints_ok`).
pub open spec fn b1_load_entry() -> Seq<MemAssert> {
    b1_weight_facts().push(b1_prefix_zero())
}

/// The load step's exit: every weight, the table and the prefix's page word (carried to every later
/// step).
pub open spec fn b1_load_exit() -> Seq<MemAssert> {
    b1_weight_facts().push(b1_table_fact()).push(b1_prefix_zero())
}

/// The prefill's entry: the prefix token (ingress), then the two weights rank 0 reads and the
/// prefix's page word (carried from the load step).
pub open spec fn b1_prefill_entry() -> Seq<MemAssert> {
    seq![
        b1_stores(b1_v_tok(0, 2), b1_t_cur(b1_n_tok())),
        b1_stores(b1_v_w_norm(0, 2), b1_t_load(b1_n_w_norm())),
        b1_stores(b1_v_w_attn(0, 4), b1_t_load(b1_n_w_attn())),
        b1_prefix_zero(),
    ]
}

/// The prefill's exit: the prefix KV page (rank 0, `PT[0]`), and the prefix's page word as it was.
pub open spec fn b1_prefill_exit() -> Seq<MemAssert> {
    seq![b1_stores(b1_v_kv_write(0, 2), b1_t_cur(b1_n_kv())), b1_prefix_zero()]
}

/// The decode's entry: the request's token on both ranks (ingress), then every weight and the table
/// (carried from the load step) and the prefix KV page at the constant page 0 (carried from the
/// prefill step: the step's own page table is written only by its unit 0, so the entry fact cannot
/// read it), and the prefix's page word.
pub open spec fn b1_decode_entry() -> Seq<MemAssert> {
    seq![
        b1_stores(b1_v_tok(0, 2), b1_t_cur(b1_n_tok())),
        b1_stores(b1_v_tok(1, 2), b1_t_cur(b1_n_tok())),
    ] + b1_weight_facts() + seq![
        b1_table_fact(),
        b1_stores(b1_v_kv_page(0, 2, PageNo(0)), b1_t_prefix(b1_n_kv())),
        b1_prefix_zero(),
    ]
}

/// The decode's exit: the emitted token, in host memory, and the prefix's page word as it was.
pub open spec fn b1_decode_exit() -> Seq<MemAssert> {
    seq![b1_stores(b1_v_next_host(), b1_t_cur(b1_n_next())), b1_prefix_zero()]
}

// ---------------------------------------------------------------- Argument frame
/// `pos` ranges over `0..=1` (the prefix position and one decode position); each buffer is its own
/// allocation of one tile (its stripe), on its device (layout's buffer table).
pub open spec fn b1_frame() -> ArgFrame {
    ArgFrame {
        params: IMap::new(|p: ParamId| p == b1_p_pos(), |p: ParamId| ParamRange { lo: 0, hi: 1 }),
        allocs: IMap::new(
            |a: AllocId| a.0 < b1_nbuf(),
            |a: AllocId|
                AllocFrame {
                    device: b1_buffer(BufferId(a.0)).device,
                    tiles: seq![lin(b1_stripe() as int, Seq::empty())],
                },
        ),
        buffers: IMap::new(
            |b: BufferId| b.0 < b1_nbuf(),
            |b: BufferId| BufferFrame { alloc: AllocId(b.0), first: 0, count: 1 },
        ),
    }
}

// ---------------------------------------------------------------- Plans and the deployment
pub open spec fn b1_plan_load() -> ExecutionPlan {
    ExecutionPlan {
        units: b1_load_unit_seq(),
        streams: b1_load_units(),
        sync: b1_load_sync(),
        entry: b1_load_entry(),
        exit: b1_load_exit(),
        frame: b1_frame(),
    }
}

pub open spec fn b1_plan_prefill() -> ExecutionPlan {
    ExecutionPlan {
        units: b1_prefill_unit_seq(),
        streams: b1_prefill_units(),
        sync: b1_prefill_sync(),
        entry: b1_prefill_entry(),
        exit: b1_prefill_exit(),
        frame: b1_frame(),
    }
}

pub open spec fn b1_plan_decode() -> ExecutionPlan {
    ExecutionPlan {
        units: b1_decode_unit_seq(),
        streams: b1_decode_units(),
        sync: b1_decode_sync(),
        entry: b1_decode_entry(),
        exit: b1_decode_exit(),
        frame: b1_frame(),
    }
}

/// The device table: the two GPUs (device ids 0 and 1, ordinals 0 and 1) and two threads of the
/// host, all in machine 0: the submitting one (device id 2) and the one that reads the emitted
/// tokens (device id 3).
pub open spec fn b1_devices() -> Seq<DeviceInfo> {
    seq![
        DeviceInfo {
            node: 0,
            kind: DeviceKind::Device { backend: seq!['c', 'u', 'd', 'a'] },
            ordinal: 0,
        },
        DeviceInfo {
            node: 0,
            kind: DeviceKind::Device { backend: seq!['c', 'u', 'd', 'a'] },
            ordinal: 1,
        },
        DeviceInfo { node: 0, kind: DeviceKind::Host, ordinal: 0 },
        DeviceInfo { node: 0, kind: DeviceKind::Host, ordinal: 1 },
    ]
}

/// The two-GPU deployment. Opaque; read through `lemma_b1_deployment`.
#[verifier::opaque]
pub open spec fn b1_deployment() -> Deployment {
    Deployment {
        reference_graph: b1_reference_graph(),
        cert: b1_cert(),
        contracts: b1_contracts(),
        plans: seq![b1_plan_load(), b1_plan_prefill(), b1_plan_decode()],
        devices: b1_devices(),
    }
}

pub proof fn lemma_b1_deployment()
    ensures
        b1_deployment().reference_graph == b1_reference_graph(),
        b1_deployment().cert == b1_cert(),
        b1_deployment().contracts == b1_contracts(),
        b1_deployment().plans == seq![b1_plan_load(), b1_plan_prefill(), b1_plan_decode()],
        b1_deployment().devices == b1_devices(),
{
    reveal(b1_deployment);
}

/// The policy environment at error bound `eps`: the policy at `eps`, the reference graph's law
/// environment and the BF16 codecs.
pub open spec fn b1_pe(eps: real) -> SemanticsEnv {
    SemanticsEnv {
        policy: b1_policy_eps(eps),
        laws: b1_reference_graph().laws,
        codecs: b1_codecs(),
    }
}

/// The reference graph's law environment is the sealed one (`seal`'s `laws_match`).
pub proof fn lemma_b1_laws_match(eps: real)
    ensures
        laws_match(b1_deployment(), b1_pe(eps)),
{
    lemma_b1_deployment();
}

// ---------------------------------------------------------------- Facts
/// Every unit of every plan names a contract the deployment has (`seal`'s `plans_have_contracts`).
pub proof fn lemma_b1_plans_have_contracts()
    ensures
        plans_have_contracts(b1_deployment()),
{
    lemma_b1_deployment();
    let d = b1_deployment();
    assert forall|q: int, u: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() implies d.contracts.contains_key(
        #[trigger] d.plans[q].units[u].contract,
    ) by {
        if q == 0 {
            assert(d.plans[q].units[u].contract == ContractId(0));
        } else if q == 1 {
            assert(d.plans[q].units[u].contract == b1_prefill_contract(u as nat));
        } else {
            assert(d.plans[q].units[u].contract == b1_decode_contract(u as nat));
        }
    }
}

/// Every plan uses at most `stream_cap()` streams and every unit names one of them (`seal`'s
/// `units_wf`).
pub proof fn lemma_b1_units_wf()
    ensures
        units_wf(b1_deployment()),
{
    lemma_b1_deployment();
    let d = b1_deployment();
    assert forall|q: int| 0 <= q < d.plans.len() implies (#[trigger] d.plans[q]).streams
        <= stream_cap() && forall|u: int|
        0 <= u < d.plans[q].units.len() ==> (#[trigger] d.plans[q].units[u]).stream
            < d.plans[q].streams by {
        assert forall|u: int| 0 <= u < d.plans[q].units.len() implies (
        #[trigger] d.plans[q].units[u]).stream < d.plans[q].streams by {
            if q == 0 {
                assert(d.plans[q].units[u].stream == 0);
            } else {
                assert(d.plans[q].units[u].stream == u as nat);
            }
        }
    }
}

/// Every event's predecessors point back (`plans_forward`'s first clause), contract by contract.
pub proof fn lemma_b1_contract_preds_back(n: nat)
    requires
        n < b1_n_contracts(),
    ensures
        forall|j: int, p: int|
            0 <= j < b1_contract_of(n).events.len() && 0 <= p < b1_contract_of(
                n,
            ).events[j].preds.len() ==> (#[trigger] b1_contract_of(n).events[j].preds[p]).0 < j,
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

/// No contract of the miniature has an operand that takes a value of another item.
proof fn lemma_b1_contract_takes_no_other_item(n: nat)
    requires
        n < b1_n_contracts(),
    ensures
        takes_no_other_item(b1_contract_of(n)),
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

/// The contract that a plan runs is one that the deployment has.
proof fn lemma_runs_one_of_its_contracts(d: Deployment, q: nat, c: ContractId)
    requires
        plans_have_contracts(d) && q < d.plans.len() && plan_runs(d, (q, c)),
    ensures
        d.contracts.contains_key(c),
{
    reveal(plan_runs);
    let u = choose|u: int|
        0 <= u < d.plans[q as int].units.len() && (#[trigger] plan_unit(d, q, u)).contract == c;
    assert(0 <= u < d.plans[q as int].units.len() && d.plans[q as int].units[u].contract == c);
}

/// An operand that is a port or a body value of the item itself names no other item.
proof fn lemma_plain_within(k: KernelContract, args: Args, m: Mem, i: int, (b, a): (int, int))
    requires
        takes_no_other_item(k) && 0 <= b < k.body.len() && 0 <= a < k.body[b].args.len(),
    ensures
        operand_within(k, args, m, k.body[b].args[a], i),
{
    reveal(operand_within);
    assert(!(k.body[b].args[a] is Carry) && !(k.body[b].args[a] is Extended));
}

/// **No operand of the miniature takes a value of an item that the core's words do not name**
/// (`seal`'s `operands_within`): each is a port or a value of its own item.
pub proof fn lemma_b1_operands_within()
    ensures
        operands_within(b1_deployment()),
{
    lemma_b1_deployment();
    lemma_b1_plans_have_contracts();
    let d = b1_deployment();
    reveal(operands_within);
    assert forall|at: (nat, ContractId), args: Args, m: Mem, i: int, b: int, a: int|
        #![trigger run_can_call(d, at, args, m, i), d.contracts[at.1].body[b].args[a]]
        at.0 < d.plans.len() && run_can_call(d, at, args, m, i) && 0 <= b
            < d.contracts[at.1].body.len() && 0 <= a
            < d.contracts[at.1].body[b].args.len() implies operand_within(
        d.contracts[at.1],
        args,
        m,
        d.contracts[at.1].body[b].args[a],
        i,
    ) by {
        reveal(run_can_call);
        let (q, c) = at;
        assert(plan_runs(d, (q, c)));
        lemma_runs_one_of_its_contracts(d, q, c);
        assert(d.contracts[at.1] == b1_contract_of(at.1.0));
        lemma_b1_contract_takes_no_other_item(at.1.0);
        lemma_plain_within(d.contracts[at.1], args, m, i, (b, a));
    }
}

/// Predecessors point back and every plan's sync pairs point forward (`seal`'s `plans_forward`).
pub proof fn lemma_b1_plans_forward()
    ensures
        plans_forward(b1_deployment()),
{
    lemma_b1_deployment();
    lemma_b1_decode_sync_closed();
    let d = b1_deployment();
    assert forall|c: ContractId, j: int, p: int|
        d.contracts.contains_key(c) && 0 <= j < d.contracts[c].events.len() && 0 <= p
            < d.contracts[c].events[j].preds.len() implies (
    #[trigger] d.contracts[c].events[j].preds[p]).0 < j by {
        lemma_b1_contract_preds_back(c.0);
        assert(d.contracts[c] == b1_contract_of(c.0));
    }
    assert forall|q: int, u: nat, v: nat|
        0 <= q < d.plans.len() && #[trigger] d.plans[q].sync.contains((u, v)) implies u < v by {
        if q == 1 {
            assert(b1_prefill_before(u, v));
        } else if q == 2 {
            assert(b1_decode_before(u, v));
        }
    }
}

// ---------------------------------------------------------------- The plans' units
/// The load plan's one unit: the table.
pub proof fn lemma_b1_load_unit(u: int)
    requires
        0 <= u < b1_deployment().plans[0].units.len(),
    ensures
        u == 0,
        contract_of(b1_deployment(), 0, u) == b1_k_table(),
        plan_unit(b1_deployment(), 0, u).binding == b1_bind_table(),
{
    reveal(b1_contract_of);
    lemma_b1_deployment();
}

/// Unit `u` of the prefill plan.
pub proof fn lemma_b1_prefill_unit(u: int)
    requires
        0 <= u < b1_deployment().plans[1].units.len(),
    ensures
        u < 3,
        contract_of(b1_deployment(), 1, u) == b1_contract_of(b1_prefill_contract(u as nat).0),
        plan_unit(b1_deployment(), 1, u).binding == b1_prefill_binding(u as nat),
{
    lemma_b1_deployment();
}

/// Unit `u` of the decode plan.
pub proof fn lemma_b1_decode_unit(u: int)
    requires
        0 <= u < b1_deployment().plans[2].units.len(),
    ensures
        u < 16,
        contract_of(b1_deployment(), 2, u) == b1_contract_of(b1_decode_contract(u as nat).0),
        plan_unit(b1_deployment(), 2, u).binding == b1_decode_binding(u as nat),
{
    lemma_b1_deployment();
}

} // verus!
