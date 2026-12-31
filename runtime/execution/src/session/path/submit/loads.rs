//! **The load's record**: what it is given (`load_given`), that `send_record` may be called for it,
//! and what its host units read (`load_fills`).
#[cfg(verus_keep_ghost)]
use {
    super::listed::{lemma_sent_later, lemma_submitted_frame_as_asked},
    crate::session::opened_ok::top_ints_of,
    crate::session::control::inbox_given::{host_item_given, hosts_given},
    crate::session::control::record_works::{first_given, given_at, given_fits, part_of},
    crate::session::homes::opened::{given_named, AllocationSourceBytes},
    crate::session::path::calls::{
        ended_stays, lasts_of, lemma_later_same, load_asks, load_fills, load_gives, records_added,
        reads_weight_part, weights_fit, InvocationSteps,
    },
    crate::session::path::groups::*,
    crate::session::path::outs::lemma_steps_most,
    crate::session::path::send::*,
    crate::session::path::view::{PathTables, PathView},
    crate::session::path::PathFault,
    crate::session::pinned_ingress::LoadedWeights,
    coral_runtime_runner::runner::plan_events::sources::HostSource,
    coral_runtime_runner::runner::record::listed::owners::lemma_listed_number,
    coral_runtime_runner::runner::record::EventWork,
    coral_runtime_plugin::plugin::backend::{Backend, HostKernel, InvocationFrame},
    coral_runtime_plugin::plugin::host_sources::LiveHostSlice,
    coral_plan_analysis::args::ints_den,
    coral_plan_ir::data::FrameData,
    coral_spec::execution::plan_verifier::{buffer_span, Deployment},
    coral_spec::execution::memory::Args,
};
use vstd::prelude::*;

verus! {

/// **What the load's record is given**: the weights, then zeros for the buffers without a weight,
/// each buffer once.
#[verifier::opaque]
pub open(in crate::session::path) spec fn load_given(
    weights: Seq<(u64, AllocationSourceBytes<'static>)>,
    given: Seq<(u64, AllocationSourceBytes<'static>)>,
) -> bool {
    &&& weights.len() <= given.len()
    &&& forall|n: int| 0 <= n < weights.len() ==> #[trigger] given[n] == weights[n]
    &&& forall|n: int, b: int|
        weights.len() <= n < given.len() && 0 <= b < given[n].1@.len() ==> #[trigger] given[n].1@[b]
            == 0
    &&& forall|i: int, j: int|
        0 <= i < j < given.len() ==> (#[trigger] given[i]).0 != (#[trigger] given[j]).0
}

/// The load plan of a path, and the integers with which its record runs.
// verus-lint: allow(no-new-open-spec): two fields side by side
pub open(in crate::session::path) spec fn load_plan_and_params<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
) -> (int, Seq<i64>) {
    (p.opened.1.load_plan, top_ints_of(p.opened.1.raw.plans@[p.opened.1.load_plan].frame))
}

/// `a` is the record that `load_weights` asks for: of plan `of.0`, with the integers `of.1`.
#[verifier::opaque]
pub open(in crate::session::path) spec fn asks_load(
    of: (int, Seq<i64>),
    weights: Seq<(u64, AllocationSourceBytes<'static>)>,
    steps: InvocationSteps,
    a: GhostInvocationRequest,
) -> bool {
    &&& a.plan == of.0 && a.ints == of.1 && a.is_load && a.starts_submission && a.steps == steps
        && a.block.0.len() == 0
    &&& load_given(weights, a.given)
}

/// The weights are still given when the zeros follow them.
proof fn lemma_all_given(
    load: LoadedWeights,
    weights: Seq<(u64, AllocationSourceBytes<'static>)>,
    given: Seq<(u64, AllocationSourceBytes<'static>)>,
)
    requires
        all_weights_given(load, weights) && load_given(weights, given),
    ensures
        all_weights_given(load, given),
{
    reveal(load_given);
    reveal(all_weights_given);
    // A term for the solver to start from.
    if load.facts.len() > 0 {
        let f = load.facts[0];
        let n = choose|n: int|
            0 <= n < weights.len() && (#[trigger] weights[n]).0 == f.0.0 && weights[n].1@ == f.1;
        assert(given[n] == weights[n]);
    }
    assert forall|x: int| #![trigger load.facts[x]] 0 <= x < load.facts.len() implies exists|n: int|

        0 <= n < given.len() && (#[trigger] given[n]).0 == load.facts[x].0.0 && given[n].1@
            == load.facts[x].1 by {
        let n = choose|n: int|
            0 <= n < weights.len() && (#[trigger] weights[n]).0 == load.facts[x].0.0
                && weights[n].1@ == load.facts[x].1;
        assert(given[n] == weights[n]);
    }
}

/// **`send_record` may be called for the load**: nothing is in flight, and every weight is given.
pub(in crate::session::path) proof fn lemma_ask_load<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    weights: Seq<(u64, AllocationSourceBytes<'static>)>,
    steps: InvocationSteps,
    a: GhostInvocationRequest,
)
    requires
        path_state(p, d) && p.sides.live() && p.next == 0,
        load_asks(p, weights),
        asks_load(load_plan_and_params(p), weights, steps, a),
        0 <= a.plan < p.opened.1.raw.plans@.len(),
    ensures
        ask_right(p, d, a),
{
    lemma_way_free(p, d);
    reveal(asks_load);
    assert(all_weights_given(p.load, weights)) by {
        reveal(load_asks);
    }
    lemma_all_given(p.load, weights, a.given);
    lemma_steps_most(p.in_flight);
    reveal(ask_right);
}

/// Before the first record nothing is in flight, and the depth allows a submission.
proof fn lemma_way_free<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d) && p.sides.live() && p.next == 0,
    ensures
        p.in_flight.len() == 0 && p.depth >= 1,
{
    reveal(path_state);
    reveal(slots_right);
    reveal(out_in_order);
}

/// **Each host unit of the load reads a part of a weight, or zeros.**
proof fn lemma_fills<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    of: Seq<HostSource>,
    weights: Seq<(u64, AllocationSourceBytes<'static>)>,
    given: Seq<(u64, AllocationSourceBytes<'static>)>,
    named: Seq<(u64, LiveHostSlice)>,
    frame: InvocationFrame,
    ws: Seq<EventWork>,
)
    requires
        load_asks(p, weights) && p.sides.live() && p.next == 0,
        load_given(weights, given),
        named.len() == given.len(),
        forall|n: int|
            0 <= n < named.len() ==> (#[trigger] named[n]).0 == given[n].0 && named[n].1@
                == given[n].1@,
        hosts_given(of, named, frame, ws),
    ensures
        load_fills(p.load, frame, ws),
{
    let load = p.load;
    reveal(load_asks);
    reveal(load_fills);
    reveal(load_given);
    assert forall|i: int|
        0 <= i < ws.len() && (#[trigger] ws[i]).work is Host implies reads_weight_part(
        load,
        frame,
        ws[i].work->Host_from.range(),
        ws[i].work->Host_from@,
    ) || forall|n: int|
        0 <= n < ws[i].work->Host_from@.len() ==> #[trigger] ws[i].work->Host_from@[n] == 0 by {
        let (src, from) = (ws[i].work->Host_from.range(), ws[i].work->Host_from@);
        assert(host_item_given(of, named, frame, ws, i)) by {
            reveal(hosts_given);
        }
        reveal(host_item_given);
        let b = of[i]->Host_buffer;
        reveal(given_at);
        let n = choose|n: int| #[trigger]
            first_given(named, b, n) && part_of(frame, b, named[n].1@, src, from);
        assert(0 <= n < named.len() && named[n].0 == b) by {
            reveal(first_given);
        }
        assert(named[n].0 == given[n].0 && named[n].1@ == given[n].1@);
        reveal(part_of);
        if n < weights.len() {
            assert(given[n] == weights[n]);
            let x = choose|x: int|
                0 <= x < load.facts.len() && (#[trigger] load.facts[x]).0.0 == weights[n].0;
            assert(weights[n].1@ == load.facts[x].1) by {
                reveal(all_weights_given);
                let m = choose|m: int|
                    0 <= m < weights.len() && (#[trigger] weights[m]).0 == load.facts[x].0.0
                        && weights[m].1@ == load.facts[x].1;
                if m < n {
                    assert(weights[m].0 != weights[n].0);
                } else if n < m {
                    assert(weights[n].0 != weights[m].0);
                }
            }
            assert(part_of(frame, load.facts[x].0.0 as u64, load.facts[x].1, src, from));
            reveal(reads_weight_part);
        } else {
            let at = src.addr().offset - coral_runtime_plugin::plugin::backend::frame_args(
                frame,
            ).base[coral_spec::execution::memory::BufferId(b as nat)].offset;
            assert forall|z: int| 0 <= z < from.len() implies #[trigger] from[z] == 0 by {
                assert(from[z] == given[n].1@[at + z]);
            }
        }
    }
}

/// **Weights that fit their buffers give `weights_fit`**: the buffer of each fact is among those
/// given, with the fact's bytes.
proof fn lemma_facts_fit(
    f: FrameData,
    ints: Seq<i64>,
    load: LoadedWeights,
    weights: Seq<(u64, AllocationSourceBytes<'static>)>,
)
    requires
        given_fits(f, ints_den(ints), weights) && all_weights_given(load, weights),
    ensures
        weights_fit(f, ints, load),
{
    reveal(weights_fit);
    reveal(all_weights_given);
    reveal(given_fits);
    assert forall|x: int, args: Args|
        #![trigger load.facts[x], buffer_span(args, f.den(), f.buffers@[load.facts[x].0.0 as int].den())]
        0 <= x < load.facts.len() && args.ints == ints_den(ints) implies load.facts[x].0.0
        < f.buffers@.len() && (buffer_span(
        args,
        f.den(),
        f.buffers@[load.facts[x].0.0 as int].den(),
    ) matches Some((lo, hi)) && load.facts[x].1.len() <= hi - lo) by {
        let n = choose|n: int|
            0 <= n < weights.len() && (#[trigger] weights[n]).0 == load.facts[x].0.0
                && weights[n].1@ == load.facts[x].1;
        assert(f.buffers@[weights[n].0 as int] == f.buffers@[load.facts[x].0.0 as int]);
    }
}

/// `load_fills` for the record that reached the runner.
proof fn lemma_load_fills<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
    weights: Seq<(u64, AllocationSourceBytes<'static>)>,
    steps: InvocationSteps,
)
    requires
        submitted_record_applied(p0, p1, d, w),
        p0.sides.live() && p0.next == 0 && load_asks(p0, weights) && asks_load(
            load_plan_and_params(p0),
            weights,
            steps,
            w.request,
        ),
    ensures
        load_fills(p1.load, w.runner_call.record.frame, w.runner_call.record.ws),
{
    reveal(submitted_record_applied);
    reveal(asks_load);
    reveal(load_asks);
    let named = w.framed.1;
    assert(named.len() == w.request.given.len() && forall|n: int|
        0 <= n < named.len() ==> (#[trigger] named[n]).0 == w.request.given[n].0 && named[n].1@
            == w.request.given[n].1@) by {
        reveal(frame_gives);
        reveal(given_named);
    }
    reveal(works_give);
    let of = choose|of: Seq<HostSource>| #[trigger]
        hosts_given(of, named, w.runner_call.record.frame, w.runner_call.record.ws);
    lemma_fills(
        p0,
        of,
        weights,
        w.request.given,
        named,
        w.runner_call.record.frame,
        w.runner_call.record.ws,
    );
}

/// **What `load_weights` guarantees once its record was sent or refused.**
pub(in crate::session::path) proof fn lemma_load_sent<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    d: Deployment,
    w: Option<SubmittedInvocationStep<B, K>>,
    weights: Seq<(u64, AllocationSourceBytes<'static>)>,
    steps: InvocationSteps,
    tables: (PathTables, PathTables),
    r: Result<(), PathFault>,
)
    requires
        path_state(p.0, d) && path_state(p.1, d) && p.0.sides.live() && p.0.next == 0,
        sent_one(p.0, p.1, d, w),
        load_asks(p.0, weights),
        w matches Some(y) ==> asks_load(load_plan_and_params(p.0), weights, steps, y.request),
        r is Ok ==> w is Some && tables.1 == tables.0 && p.1.next == 1,
        given_fits(
            p.0.opened.1.raw.plans@[p.0.opened.1.load_plan].frame,
            ints_den(load_plan_and_params(p.0).1),
            weights,
        ),
        p.1.sides.live() == (r is Ok),
    ensures
        load_gives(p, tables, steps, r),
{
    let (p0, p1) = p;
    lemma_state(p0, d);
    lemma_state(p1, d);
    lemma_listed_number(p0.host, p0.sides, p0.lists, d);
    lemma_way_free(p0, d);
    lemma_sent_later(p0, p1, d, w);
    reveal(sent_one);
    reveal(ended_stays);
    reveal(records_added);
    match w {
        Some(y) => {
            lemma_load_fills(p0, p1, d, y, weights, steps);
            assert(all_weights_given(p0.load, weights)) by {
                reveal(load_asks);
            }
            lemma_facts_fit(
                p0.opened.1.raw.plans@[p0.opened.1.load_plan].frame,
                load_plan_and_params(p0).1,
                p0.load,
                weights,
            );
            let h = lemma_submitted_frame_as_asked(p0, p1, d, y);
            reveal(asks_load);
            reveal(submitted_record_applied);
            assert(0 <= y.request.plan) by {
                reveal(ask_right);
            }
            if r is Ok {
                assert(y.runner_call.tickets is Some) by {
                    reveal(runner_said);
                }
                reveal(in_flight_extended);
                assert(p1.lists.0[0] == y.runner_call.record);
                assert(sent_whole(p1.lists.0, 0));
                assert(p1.in_flight.drop_last() == p0.in_flight);
                assert(lasts_of(p1.in_flight) =~= seq![0nat]);
            }
        },
        None => {
            reveal(refused);
        },
    }
    reveal(load_gives);
}

/// **What a load that sent nothing guarantees**: the path had ended before, or ended in this call.
pub(in crate::session::path) proof fn lemma_load_none<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    d: Deployment,
    steps: InvocationSteps,
    tables: (PathTables, PathTables),
    r: Result<(), PathFault>,
)
    requires
        path_state(p.0, d) && path_state(p.1, d),
        if p.0.sides.live() {
            sent_one(p.0, p.1, d, None)
        } else {
            p.1 == p.0 && tables.1 is None
        },
        r is Err && !p.1.sides.live(),
    ensures
        load_gives(p, tables, steps, r),
{
    lemma_state(p.0, d);
    if p.0.sides.live() {
        lemma_sent_later(p.0, p.1, d, None);
        reveal(sent_one);
        reveal(refused);
    } else {
        lemma_later_same(p.0);
    }
    reveal(ended_stays);
    reveal(records_added);
    reveal(load_gives);
}

} // verus!
