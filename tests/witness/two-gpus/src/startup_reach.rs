//! **Both plans of a real deployment meet the value half of `reaching_defs_ok`**, whenever the
//! shape is proper (`shape_ok`). The proof is `flow` on the plans' tables (`places`) and their
//! frames (`startup_frames`). The integer parts hold too: the one integer fact an event assumes is
//! the sampler's, that a position is not negative.
use crate::deploy::*;
use crate::flow::*;
use crate::full::*;
use crate::ingress_copy::*;
use crate::local::*;
use crate::meet_table::*;
use crate::places::*;
use crate::sampler::*;
use crate::startup_bind::*;
use crate::startup_frames::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// **Every value reaches its reader, in both plans.**
pub proof fn lemma_split_values(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    requires
        shape_ok(z),
    ensures
        reaching_values_ok(d_split(g1, p, z, codec)),
{
    let d = d_split(g1, p, z, codec);
    assert forall|w: EvaluationContext, st: PlanInvocation, env: Env| #[trigger]
        reach_premises(d, w, st, env) implies {
        &&& producers_first(d, st)
        &&& forall|u: int|
            0 <= u < st.units.len() && #[trigger] outputs_before(w.codecs, d, st, env, u)
                ==> unit_inputs_stored(w.codecs, d, st, env, u)
        &&& outputs_before(w.codecs, d, st, env, st.units.len() as int) ==> exit_holds(
            w.codecs,
            d,
            st,
            env,
        )
    } by {
        let fl = plan_flow(st.plan, codec);
        assert(st.plan < 2);
        if st.plan == 0 {
            lemma_load_is(g1, p, z, codec);
            lemma_load_flow(codec);
        } else {
            lemma_serve_is(g1, p, z, codec);
            lemma_serve_flow(codec);
        }
        assert(args_ok(d, st.plan, st.args));
        assert(flow_run(d, fl, sem_of(w), st));
        lemma_frame_regions(g1, p, z, codec, st.plan, st.args);
        lemma_flow_values(d, fl, w, st, frame_region(z, st.plan, st.args), env);
    }
}

/// Every exit fact of a table's plan is a stored value.
proof fn lemma_flow_exits_stored(d: Deployment, q: nat, fl: Flow, x: int)
    requires
        flow_is(d, q, fl),
        0 <= x < d.plans[q as int].exit.len(),
    ensures
        d.plans[q as int].exit[x] is Stores,
{
    lemma_is_plan(d, q, fl);
    assert(d.plans[q as int].exit[x] == stored(fl.exit[x]));
}

/// Each plan of the deployment is its table.
pub(crate) proof fn lemma_plan_is(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    q: nat,
)
    requires
        q < 2,
    ensures
        flow_is(d_split(g1, p, z, codec), q, plan_flow(q, codec)),
        d_split(g1, p, z, codec).plans.len() == 2,
{
    lemma_load_is(g1, p, z, codec);
    lemma_serve_is(g1, p, z, codec);
}

/// Plan `q`'s table, its static check and its buffers, for arguments its frame admits.
proof fn lemma_plan_table(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    q: nat,
    args: Args,
)
    requires
        shape_ok(z),
        q < 2,
        args_ok(d_split(g1, p, z, codec), q, args),
    ensures
        flow_is(d_split(g1, p, z, codec), q, plan_flow(q, codec)),
        flow_ok(plan_flow(q, codec)),
        regions_ok(args, plan_flow(q, codec), frame_region(z, q, args)),
{
    lemma_plan_is(g1, p, z, codec, q);
    if q == 0 {
        lemma_load_flow(codec);
    } else {
        lemma_serve_flow(codec);
    }
    lemma_frame_regions(g1, p, z, codec, q, args);
}

/// Event `(u, j)`'s integer fact `f` has its source: what the earlier copy that the table names
/// promises.
proof fn lemma_split_event_src(sr: SplitRun, q: nat, args: Args, u: int, j: int, f: int)
    requires
        shape_ok(sr.z),
        q < 2,
        args_ok(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, args),
        plan_event(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, u, j),
        0 <= f < contract_of(
            d_split(sr.reference_graph, sr.p, sr.z, sr.codec),
            q,
            u,
        ).events[j].int_pre.len(),
    ensures
        int_fact_sourced(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, args, u, j, f),
{
    let (g1, p, z, codec) = (sr.reference_graph, sr.p, sr.z, sr.codec);
    lemma_plan_table(g1, p, z, codec, q, args);
    lemma_split_posts_meet(sr, q, u, j);
    lemma_flow_int_src(
        FlowAt {
            d: d_split(g1, p, z, codec),
            q,
            fl: plan_flow(q, codec),
            args,
            rg: frame_region(z, q, args),
        },
        u,
        j,
        f,
    );
}

/// The integer facts an event takes from an earlier event's end come from an event it meets: the
/// sampler's launch on rank `r` takes the fact of rank `r`'s copy of the positions
/// (`lemma_pos_meets`); no other event takes one.
proof fn lemma_split_posts_meet(sr: SplitRun, q: nat, u: int, j: int)
    requires
        q < 2,
        plan_event(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, u, j),
    ensures
        posts_meet_at(
            d_split(sr.reference_graph, sr.p, sr.z, sr.codec),
            q,
            plan_flow(q, sr.codec),
            u,
            j,
        ),
{
    let (g1, p, z, codec) = (sr.reference_graph, sr.p, sr.z, sr.codec);
    let d = d_split(g1, p, z, codec);
    let fl = plan_flow(q, codec);
    reveal(posts_meet_at);
    lemma_split_flow_split(sr, q, u, j);
    if q == 1 && u == 24 && j < 2 {
        lemma_pos_meets(sr, j);
        assert(unit_pres(fl.units[u])[j][0].src == IntFrom::Post(10 + j, 0));
    }
}

/// How plan `q`'s table splits unit `u`'s events: a load unit by `load_split`, a serving unit by
/// `unit_split`.
proof fn lemma_split_flow_split(sr: SplitRun, q: nat, u: int, j: int)
    requires
        q < 2,
        plan_event(d_split(sr.reference_graph, sr.p, sr.z, sr.codec), q, u, j),
    ensures
        0 <= u,
        q == 0 ==> plan_flow(q, sr.codec).units[u].split == load_split(u),
        q == 1 ==> u < 27 && plan_flow(q, sr.codec).units[u].split == unit_split(u),
{
    let codec = sr.codec;
    let d = d_split(sr.reference_graph, sr.p, sr.z, codec);
    reveal(plan_event);
    if q == 0 {
        reveal(load_flow);
        lemma_load_plan_units(codec);
        assert(d.plans[0].units == load_plan(codec).units);
    } else {
        reveal(serve_flow);
        lemma_serve_plan_ingress(codec);
        assert(d.plans[1].units == serve_plan(codec).units);
    }
}

/// Every exit fact is a stored value.
proof fn lemma_split_exits(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    q: nat,
    x: int,
)
    requires
        q < 2,
        0 <= x < d_split(g1, p, z, codec).plans[q as int].exit.len(),
    ensures
        d_split(g1, p, z, codec).plans[q as int].exit[x] is Stores,
{
    lemma_plan_is(g1, p, z, codec, q);
    lemma_flow_exits_stored(d_split(g1, p, z, codec), q, plan_flow(q, codec), x);
}

/// **Every integer fact an event assumes has a source**, and no exit fact needs one.
proof fn lemma_split_srcs(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    requires
        shape_ok(z),
    ensures
        int_facts_sourced(d_split(g1, p, z, codec)),
{
    let d = d_split(g1, p, z, codec);
    lemma_plan_is(g1, p, z, codec, 0);
    assert forall|q: nat, args: Args, u: int, j: int, f: int|
        q < d.plans.len() && args_ok(d, q, args) && plan_event(d, q, u, j) && 0 <= f < contract_of(
            d,
            q,
            u,
        ).events[j].int_pre.len() implies #[trigger] int_fact_sourced(d, q, args, u, j, f) by {
        lemma_split_event_src(SplitRun { reference_graph: g1, p, z, codec }, q, args, u, j, f);
    }
    assert forall|q: nat, args: Args, x: int|
        q < d.plans.len() && args_ok(d, q, args) && 0 <= x < d.plans[q as int].exit.len() && !(
        d.plans[q as int].exit[x] is Stores) implies #[trigger] exit_fact_sourced(
        d,
        q,
        args,
        x,
    ) by {
        lemma_split_exits(g1, p, z, codec, q, x);
    }
}

/// In one record every event had its integer precondition, and the exit's integer facts hold (it
/// has none).
proof fn lemma_split_record_ints(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    st: PlanInvocation,
)
    requires
        shape_ok(z),
        invocation_shape_ok(d_split(g1, p, z, codec), st),
        invocation_args_ok(d_split(g1, p, z, codec), st),
        int_entry_holds(d_split(g1, p, z, codec), st),
        events_physical_ok(d_split(g1, p, z, codec), st),
    ensures
        events_int_pre(d_split(g1, p, z, codec), st),
        int_exit_holds(d_split(g1, p, z, codec), st),
{
    let d = d_split(g1, p, z, codec);
    lemma_plan_is(g1, p, z, codec, st.plan);
    lemma_plan_table(g1, p, z, codec, st.plan, st.args);
    lemma_flow_ints(d, plan_flow(st.plan, codec), st, frame_region(z, st.plan, st.args));
    assert forall|x: int| 0 <= x < d.plans[st.plan as int].exit.len() implies (
    #[trigger] d.plans[st.plan as int].exit[x]) is Stores by {
        lemma_split_exits(g1, p, z, codec, st.plan, x);
    }
}

/// The integer parts: the sampler's position facts come from the ranks' copies of the positions,
/// which promise them; no exit fact is an integer fact.
pub proof fn lemma_split_ints(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    requires
        shape_ok(z),
    ensures
        int_facts_sourced(d_split(g1, p, z, codec)),
        reaching_defs_int_ok(d_split(g1, p, z, codec)),
{
    let d = d_split(g1, p, z, codec);
    lemma_split_srcs(g1, p, z, codec);
    assert forall|st: PlanInvocation| #[trigger]
        invocation_shape_ok(d, st) && invocation_args_ok(d, st) && int_entry_holds(d, st)
            && events_physical_ok(d, st) implies events_int_pre(d, st) && int_exit_holds(d, st) by {
        lemma_split_record_ints(g1, p, z, codec, st);
    }
}

/// The load plan's order between units is transitive.
proof fn lemma_load_sync_closed()
    ensures
        forall|u1: nat, u2: nat, u3: nat| #[trigger]
            load_sync().contains((u1, u2)) && #[trigger] load_sync().contains((u2, u3))
                ==> load_sync().contains((u1, u3)),
{
}

/// The serving plan's order between units is transitive.
proof fn lemma_serve_sync_closed()
    ensures
        forall|u1: nat, u2: nat, u3: nat| #[trigger]
            serve_sync().contains((u1, u2)) && #[trigger] serve_sync().contains((u2, u3))
                ==> serve_sync().contains((u1, u3)),
{
}

/// The two plans' orders, by name.
proof fn lemma_plan_syncs(codec: CodecId)
    ensures
        load_plan(codec).sync == load_sync(),
        serve_plan(codec).sync == serve_sync(),
{
    reveal(load_plan);
    reveal(serve_plan);
}

/// Both plans' orders between units are transitive.
proof fn lemma_sync_closed(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    ensures
        ({
            let d = d_split(g1, p, z, codec);
            forall|q: int, u1: nat, u2: nat, u3: nat|
                0 <= q < d.plans.len() && #[trigger] d.plans[q].sync.contains((u1, u2))
                    && #[trigger] d.plans[q].sync.contains((u2, u3)) ==> d.plans[q].sync.contains(
                    (u1, u3),
                )
        }),
{
    let d = d_split(g1, p, z, codec);
    lemma_plan_syncs(codec);
    lemma_load_sync_closed();
    lemma_serve_sync_closed();
    assert(d.plans[0].sync == load_sync() && d.plans[1].sync == serve_sync());
}

/// Both plans list happens-before closed: no event has a predecessor, and the sync edges are
/// transitive.
pub proof fn lemma_split_closed(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    ensures
        plans_closed(d_split(g1, p, z, codec)),
{
    let d = d_split(g1, p, z, codec);
    assert forall|c: ContractId| #[trigger] d.contracts.contains_key(c) implies no_preds(
        d.contracts[c],
    ) by {
        lemma_contract_no_preds(codec, c);
    }
    lemma_sync_closed(g1, p, z, codec);
}

/// **`reaching_defs_ok`, all three parts of its draft, holds of the two-GPU deployment.**
pub proof fn lemma_split_reaching(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId)
    requires
        shape_ok(z),
    ensures
        int_facts_sourced(d_split(g1, p, z, codec)),
        reaching_defs_int_ok(d_split(g1, p, z, codec)),
        reaching_values_ok(d_split(g1, p, z, codec)),
        plans_closed(d_split(g1, p, z, codec)),
{
    lemma_split_ints(g1, p, z, codec);
    lemma_split_values(g1, p, z, codec);
    lemma_split_closed(g1, p, z, codec);
}

} // verus!
