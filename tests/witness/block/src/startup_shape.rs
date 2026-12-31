//! What the startup check decides of the plans' shape: streams, the order of units, that a unit
//! computes no leaf, and the clauses about integer facts and collectives: the one event with facts,
//! the round's, has them from the ranges of its parameters, and each event has one launch.
use crate::model::*;
#[cfg(verus_keep_ghost)]
use crate::facts::*;
use crate::plans::*;
#[cfg(verus_keep_ghost)]
use crate::startup_graph::*;
#[cfg(verus_keep_ghost)]
use coral_decode_rules::block::graph::node;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// The contract of unit 0 of plan `q`; the plan's other units have the next ones.
pub open spec fn first_contract(q: nat) -> nat {
    if q == 0 {
        0
    } else if q == 1 {
        2
    } else {
        5
    }
}

/// How many units plan `q` has.
pub open spec fn units_in(q: nat) -> nat {
    if q == 1 {
        3
    } else {
        2
    }
}

/// Plan `q`.
pub open spec fn plan_at(q: nat) -> ExecutionPlan {
    if q == 0 {
        input_plan()
    } else if q == 1 {
        round_plan()
    } else {
        load_plan()
    }
}

/// The three plans.
pub proof fn lemma_plan_count()
    ensures
        block_d().plans.len() == 3,
{
    lemma_block_deployment();
}

/// How many units each has.
pub proof fn lemma_unit_count(q: nat)
    requires
        q < 3,
    ensures
        block_d().plans[q as int].units.len() == units_in(q),
{
    lemma_block_deployment();
}

/// **Unit `u` of plan `q` runs contract `first_contract(q) + u`.**
pub proof fn lemma_unit(q: nat, u: int)
    requires
        q < 3,
        0 <= u < units_in(q),
    ensures
        block_d().plans.len() == 3,
        block_d().plans[q as int] == plan_at(q),
        block_d().plans[q as int].units.len() == units_in(q),
        plan_unit(block_d(), q, u) == plan_at(q).units[u],
        plan_unit(block_d(), q, u).contract == ContractId((first_contract(q) + u) as nat),
        block_d().contracts.contains_key(plan_unit(block_d(), q, u).contract),
        contract_of(block_d(), q, u) == contract_at((first_contract(q) + u) as nat),
{
    lemma_block_deployment();
}

/// `k` has one event with one launch, which waits for no other event and states no integer fact but
/// of its parameters.
pub open spec fn one_plain_event(k: KernelContract) -> bool {
    &&& k.events.len() == 1
    &&& k.events[0].launches.len() == 1 && k.events[0].preds.len() == 0
    &&& plain_facts(k.events[0].int_pre) && k.events[0].int_post.len() == 0
}

proof fn lemma_copies_plain()
    ensures
        forall|
            by: (nat, nat, Option<DeviceId>),
            src: CopyEnd,
            dst: CopyEnd,
            n: int,
            from: MemAssert,
            to: MemAssert,
        |
            one_plain_event(#[trigger] copy_contract(by, src, dst, n, from, to)),
{
}

/// The round's facts speak of parameters alone.
pub proof fn lemma_bounds_plain()
    ensures
        plain_facts(round_bounds()) && round_bounds().len() == 8,
{
    reveal(round_bounds);
}

proof fn lemma_others_plain()
    ensures
        one_plain_event(round_contract()) && one_plain_event(read_contract()),
{
    lemma_bounds_plain();
}

/// **Every contract has one event with one launch.**
pub proof fn lemma_one_event(c: nat)
    requires
        c < 7,
    ensures
        one_plain_event(contract_at(c)),
{
    lemma_copies_plain();
    lemma_others_plain();
}

/// Streams, contracts and the law environment.
pub proof fn lemma_units_ok()
    ensures
        units_wf(block_d()),
        plans_have_contracts(block_d()),
        laws_match(block_d(), block_env()),
{
    lemma_block_deployment();
    let d = block_d();
    assert forall|q: int, u: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() implies d.contracts.contains_key(
        #[trigger] d.plans[q].units[u].contract,
    ) by {
        lemma_unit(q as nat, u);
    }
}

/// The plans' order points forward and is closed.
pub proof fn lemma_order_ok()
    ensures
        plans_forward(block_d()),
        plans_closed(block_d()),
{
    lemma_block_deployment();
    let d = block_d();
    assert forall|c: ContractId, j: int|
        d.contracts.contains_key(c) && 0 <= j < d.contracts[c].events.len() implies (
    #[trigger] d.contracts[c].events[j]).preds.len() == 0 by {
        lemma_one_event(c.0);
    }
}

/// No unit computes the prompt or the weight.
pub proof fn lemma_bodies_ok()
    ensures
        bodies_not_leaves(block_d()),
{
    lemma_block_deployment();
    lemma_optimized_graph_same();
    let d = block_d();
    assert forall|q: int, u: int, bi: int|
        #![trigger d.plans[q].units[u].binding.body_nodes[bi]]
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= bi < contract_of(
            d,
            q as nat,
            u,
        ).body.len() implies {
        let n = d.plans[q].units[u].binding.body_nodes[bi];
        &&& optimized_graph(d).nodes.contains_key(n)
        &&& optimized_graph(d).kinds.contains_key(optimized_graph(d).nodes[n].op)
        &&& !(optimized_graph(d).kinds[optimized_graph(d).nodes[n].op] is ClientInput)
        &&& !(optimized_graph(d).kinds[optimized_graph(d).nodes[n].op] is Weight)
    } by {
        lemma_unit(q as nat, u);
        assert(q == 1 && u == 0);
        assert(bi == 0 || bi == 1 || bi == 2);
    }
}

/// No event has a second launch.
pub proof fn lemma_joints_ok()
    ensures
        joints_plain(block_d()),
{
    reveal(joints_plain);
    lemma_block_deployment();
    let d = block_d();
    assert forall|q: nat, u: int, j: int| #[trigger]
        plan_event(d, q, u, j) && q < d.plans.len() implies contract_of(
        d,
        q,
        u,
    ).events[j].launches.len() == 1 by {
        lemma_unit(q, u);
        lemma_one_event((first_contract(q) + u) as nat);
    }
}

/// Every exit fact is about a stored value.
proof fn lemma_exits_stored(q: nat, x: int)
    requires
        q < 3,
        0 <= x < block_d().plans[q as int].exit.len(),
    ensures
        block_d().plans[q as int].exit[x] is Stores,
{
    lemma_block_deployment();
}

/// **The integer facts of contract `c` hold at every argument of its plan**, at any memory.
pub proof fn lemma_facts_hold(c: nat, args: Args, m: Mem)
    requires
        c < 7,
        c == 2 ==> args_ok(block_d(), 1, args),
    ensures
        ints_hold(contract_at(c).events[0].int_pre, m, args),
        forall|f: int|
            0 <= f < contract_at(c).events[0].int_pre.len() ==> !(#[trigger] contract_at(
                c,
            ).events[0].int_pre[f] is Stores),
{
    lemma_which_facts(c);
    if c == 2 {
        lemma_block_deployment();
        let f = block_d().plans[1].frame;
        assert(f == frame_at(1));
        assert(f.params.contains_key(ParamId(0)) && f.params.contains_key(ParamId(1))
            && f.params.contains_key(ParamId(2)) && f.params.contains_key(ParamId(3)));
        lemma_round_facts(args, m);
    }
}

/// Only the round states facts.
pub proof fn lemma_which_facts(c: nat)
    requires
        c < 7,
    ensures
        contract_at(c).events[0].int_pre == if c == 2 {
            round_bounds()
        } else {
            seq![]
        },
{
}

/// The numbers of the round's fact `k`: rows and words are 1, `before` is 0 or 1, the request slot
/// is 0.
spec fn bound_at(k: int) -> (int, int, nat) {
    if k == 0 {
        (1, -1, 0)
    } else if k == 1 {
        (-1, 1, 0)
    } else if k == 2 {
        (1, -1, 1)
    } else if k == 3 {
        (-1, 1, 1)
    } else if k == 4 {
        (1, -1, 2)
    } else if k == 5 {
        (0, 1, 2)
    } else if k == 6 {
        (0, -1, 3)
    } else {
        (0, 1, 3)
    }
}

proof fn lemma_bound_at(k: int)
    requires
        0 <= k < 8,
    ensures
        round_bounds()[k] == param_bound(bound_at(k).0, bound_at(k).1, bound_at(k).2),
{
    reveal(round_bounds);
}

/// Fact `k` of the round: which parameter it bounds, and that the bound holds.
proof fn lemma_round_fact(args: Args, m: Mem, k: int)
    requires
        0 <= k < 8,
        args.ints.contains_key(ParamId(0)) && args.ints[ParamId(0)] == 1 && args.ints.contains_key(
            ParamId(1),
        ) && args.ints[ParamId(1)] == 1,
        args.ints.contains_key(ParamId(2)) && 0 <= args.ints[ParamId(2)] <= 1
            && args.ints.contains_key(ParamId(3)) && args.ints[ParamId(3)] == 0,
    ensures
        int_fact_holds(m, args, round_bounds()[k]),
{
    let (c, f, p) = bound_at(k);
    lemma_bound_at(k);
    lemma_bound_holds(m, args, c, f, p);
}

/// The round's facts, from the ranges of its four parameters.
pub proof fn lemma_round_facts(args: Args, m: Mem)
    requires
        args.ints.contains_key(ParamId(0)) && args.ints[ParamId(0)] == 1 && args.ints.contains_key(
            ParamId(1),
        ) && args.ints[ParamId(1)] == 1,
        args.ints.contains_key(ParamId(2)) && 0 <= args.ints[ParamId(2)] <= 1
            && args.ints.contains_key(ParamId(3)) && args.ints[ParamId(3)] == 0,
    ensures
        ints_hold(round_bounds(), m, args),
{
    lemma_bounds_plain();
    assert(int_facts_hold(round_bounds(), m, args)) by {
        reveal(int_facts_hold);
        assert forall|k: int| 0 <= k < 8 implies int_fact_holds(
            m,
            args,
            #[trigger] round_bounds()[k],
        ) by {
            lemma_round_fact(args, m, k);
        }
    }
    lemma_ints_from(round_bounds(), m, args);
}

/// Fact `f` of event `(u, j)` follows from the arguments.
proof fn lemma_fact_found(q: nat, args: Args, u: int, j: int, f: int)
    requires
        q < 3 && plan_event(block_d(), q, u, j) && 0 <= f < contract_of(
            block_d(),
            q,
            u,
        ).events[j].int_pre.len(),
    ensures
        int_fact_sourced(block_d(), q, args, u, j, f),
{
    let d = block_d();
    let a = contract_of(d, q, u).events[j].int_pre[f];
    lemma_plan_event(q, u, j);
    let c = (first_contract(q) + u) as nat;
    lemma_which_facts(c);
    assert(args_fact(d, q, a)) by {
        reveal(args_fact);
        assert forall|args2: Args, m: Mem| args_ok(d, q, args2) implies #[trigger] holds(
            no_codecs(),
            m,
            args2,
            IMap::empty(),
            a,
            IMap::empty(),
        ) by {
            lemma_facts_hold(c, args2, m);
        }
    }
    lemma_facts_hold_kind(c);
    assert(loads_no_word(a)) by {
        reveal(loads_no_word);
        lemma_bounds_plain();
        lemma_bound_at(f);
    }
    assert(int_fact_source_valid(d, q, u, j, a, IntFactSource::Args));
    assert(no_writer_between(d, q, args, u, j, a, IntFactSource::Args));
}

/// No fact is about a stored value.
proof fn lemma_facts_hold_kind(c: nat)
    requires
        c < 7,
    ensures
        forall|f: int|
            0 <= f < contract_at(c).events[0].int_pre.len() ==> !(#[trigger] contract_at(
                c,
            ).events[0].int_pre[f] is Stores),
{
    lemma_one_event(c);
}

/// Event `(u, j)` of plan `q` is the one of contract `first_contract(q) + u`.
proof fn lemma_plan_event(q: nat, u: int, j: int)
    requires
        q < 3 && plan_event(block_d(), q, u, j),
    ensures
        j == 0 && 0 <= u < units_in(q) && first_contract(q) + u < 7 && contract_of(block_d(), q, u)
            == contract_at((first_contract(q) + u) as nat),
        first_contract(q) + u == 2 ==> q == 1,
{
    lemma_unit_count(q);
    lemma_unit(q, u);
    lemma_one_event((first_contract(q) + u) as nat);
}

/// **Every integer fact comes from the arguments**, and no plan ends with one.
pub proof fn lemma_ints_ok()
    ensures
        int_facts_sourced(block_d()),
        reaching_defs_int_ok(block_d()),
{
    lemma_block_deployment();
    let d = block_d();
    assert forall|q: nat, args: Args, u: int, j: int, f: int|
        q < d.plans.len() && args_ok(d, q, args) && plan_event(d, q, u, j) && 0 <= f < contract_of(
            d,
            q,
            u,
        ).events[j].int_pre.len() implies #[trigger] int_fact_sourced(d, q, args, u, j, f) by {
        lemma_fact_found(q, args, u, j, f);
    }
    assert forall|q: nat, x: int|
        q < d.plans.len() && 0 <= x < d.plans[q as int].exit.len() implies (
    #[trigger] d.plans[q as int].exit[x]) is Stores by {
        lemma_exits_stored(q, x);
    }
    assert forall|st: PlanInvocation| #[trigger]
        invocation_shape_ok(d, st) && invocation_args_ok(d, st) && int_entry_holds(d, st)
            && events_physical_ok(d, st) implies events_int_pre(d, st) && int_exit_holds(d, st) by {
        assert forall|u: int, j: int|
            0 <= u < st.units.len() && 0 <= j < st.units[u].events.len() implies ints_hold(
            contract_of(d, st.plan, u).events[j].int_pre,
            (#[trigger] st.units[u].events[j]).m0,
            st.args,
        ) by {
            assert(plan_event(d, st.plan, u, j));
            lemma_plan_event(st.plan, u, j);
            lemma_facts_hold(
                (first_contract(st.plan) + u) as nat,
                st.args,
                st.units[u].events[j].m0,
            );
        }
    }
}

} // verus!
