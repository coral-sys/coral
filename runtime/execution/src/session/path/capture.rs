//! **The captured graphs of the plans**, made once at startup (`capture_plans`). For each plan and
//! each GPU, the plan's launches are packed for the buffers that no record moves. If the plan is to
//! be captured (`PlanData::captured` is `Some`), each stretch of such launches in the plan's
//! grouped list (`by_gpu`) is then captured as one graph.
//!
//! An eager plan, one whose `captured` is `None`, gets no graph (`no_graph`): each of its records
//! launches the plan's own list. Its launches are packed here all the same, on every GPU, so a
//! launch that a GPU never takes ends verified startup and not a request.
//!
//! Each graph is put on the session's list at once, on its GPU's row, even if a later capture fails
//! or the plan replays nothing. So the list always has every handle's live graphs (`graphs_owned`),
//! which the teardown requires.
//!
//! A launch in no captured stretch is submitted by itself, between the graphs, if it is not a
//! collective (`pieces_in`). The grouped list has all collectives of one GPU before the first of
//! the next GPU, so a collective outside the graphs, on any GPU, leaves the plan without any slice.
//!
//! A plan that is to be captured and has a collective gets its graphs, with every collective in one
//! of them, or verified startup is refused ([`PlansNotCaptured::LooseCollective`]). `captured`
//! alone is a request, and its result is known here. The vendor's library treats a collective that
//! is called outside a graph as a new one at each step. It has room for a limited number, and does
//! not report when it is full. If more than one submission may be in flight, this applies to every
//! plan with a collective, also to an eager one, and every launch of the plan must be in a graph.
//!
//! Three cases look alike and differ. A launch that cannot be packed before its record, since it
//! reads a parameter or names a GPU buffer that moves, is in no graph, and verified startup
//! continues. A launch that its GPU refuses even in a whole record, with every buffer at its home
//! and every parameter at the top of its range, ends verified startup
//! ([`PlansNotCaptured::Refused`]): a record of the plan at those values would end the session. A
//! capture that the GPU refuses ends it too ([`PlansNotCaptured::Graph`]): to continue without the
//! graph would serve slowly and not report it.
//!
//! **The backend orders the launches of a graph, and the order is checked here.** It may let two
//! launches run at one time. Each capture is told which earlier launches every launch must come
//! behind (`run_needs`), and a graph that does not keep one of these ends verified startup
//! ([`PlansNotCaptured::Order`]).
use crate::session::control::record_works::keep_launches;
use crate::session::homes::opened::SessionAllocations;
use crate::session::opened::load_ints::top_ints;
use crate::session::opened_plans::{OpenedPlans, PlanOpened};
use crate::session::path::place::is_host_row;
use crate::session::path::PlanRuns;
use coral_collections::nested_lists::NestedLists;
use coral_collections::ragged::Ragged;
use coral_runtime_table_checks::staged_facts::record_params::InvocationParams;
use coral_runtime_table_checks::staged_facts::table_open::{first_collective, joins_x};
use coral_runtime_runner::runner::packed::PackedLaunches;
use coral_runtime_runner::runner::plan_events::grouped::by_gpu;
use coral_runtime_runner::runner::plan_events::{Doing, PlanEvent, PlanEvents};
use coral_runtime_runner::runner::record::runs_at::RunAt;
use coral_runtime_runner::runner::run_order::{run_needs, PlanClocks};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::run_order::{
    keeps_plan, lemma_all_needed, lemma_needs_kept, needs_right,
};
use coral_runtime_runner::runner::runs::{capture_run, owner_ends, runs_on, PlanRun};
use coral_runtime_runner::runner::sides::replay::RunGraph;
use coral_runtime_runner::runner::sides::Sides;
use coral_plan_analysis::meets_earlier::all_earlier;
use coral_plan_ir::data::{DeploymentData, LaunchData};
use coral_runtime_plugin::plugin::backend::{Backend, Fault, HostKernel, InvocationFrame};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    crate::session::opened_plans::{plan_opened, plans_opened},
    crate::session::homes::fixed::bases_in_order,
    crate::session::homes::params_fit,
    crate::session::opened::LeafShapes,
    crate::session::path::graphs::{
        calls_packed, captured_more, launches_in, lemma_graphs_made, lemma_plan_made_kept, on_gpu,
        plan_captured, slice_made,
    },
    crate::session::path::groups::{
        captures_live, eager_unsliced, graphs_right, lemma_captures_live, list_grouped, pieces_in,
        places_kept, places_once, collectives_captured,
    },
    coral_runtime_table_checks::staged_facts::table_open::{contract_at, joins, no_collective},
    coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit},
    coral_runtime_runner::runner::record::work_list::in_slice,
    coral_runtime_runner::runner::packed::{launch_denotations, bases_included},
    coral_runtime_runner::host_units::PlanRead,
    coral_runtime_runner::runner::plan_events::grouped::lemma_rest_kept,
    coral_runtime_runner::runner::plan_events::{
        event_data, events_match, lemma_event_parts, one_fill_owner, pairs_ok, PlanOwner,
    },
    coral_runtime_runner::runner::runs::{
        captured_from, captured_on, lemma_owned_after_capture, lemma_plan_run, lemma_run_packed,
        lists_kept, only_captured, plan_run, run_packed,
    },
    coral_runtime_runner::runner::sides::teardown::{graphs_listed, graphs_owned},
    coral_runtime_table_checks::session_library::SessionLibrary,
    coral_plan_verifier::verify::VerifiedDeployment,
    coral_runtime_plugin::plugin::backend::{frame_args, kept, packs, same_handle},
    coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile,
    coral_runtime_plugin::plugin::checkpoint::CheckpointFormat,
    coral_spec::execution::memory::{DeviceId, Mem},
    coral_spec::execution::run::launches_on,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;

pub use refused::PlansNotCaptured;

/// Why the graphs were not made. This is a module of its own because Verus generates undocumented
/// accessors for a variant with data, and only this module allows them.
mod refused {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use crate::session::homes::FrameFault;
    use coral_runtime_plugin::plugin::backend::Fault;
    use vstd::prelude::*;

    verus! {

/// Why the graphs were not made, or why an eager plan's launches were refused. The graphs
/// captured before are in the session's list.
#[derive(Debug)]
pub enum PlansNotCaptured {
    /// Event `event` of plan `plan`'s grouped list is a launch with a number out of range.
    Launch { plan: usize, event: usize },
    /// Plan `plan` has no arguments at the top of its parameters' ranges.
    Frame { plan: usize, why: FrameFault },
    /// A GPU refuses the launches of event `event` of plan `plan`'s grouped list, in a whole
    /// record with every buffer at its home and every parameter at the top of its range. This
    /// is the GPU's own answer and not a rule of the engine: a launch that only reads a
    /// parameter, or names a GPU buffer that moves, is accepted there. No supported GPU accepts
    /// a copy from another GPU's memory as a launch.
    Refused { plan: usize, event: usize, fault: Fault },
    /// Plan `plan` has a collective that is in no graph, although the plan is to be captured or
    /// more than one submission may be in flight. Its records would call the collective outside
    /// a graph: as a new one at each step, and perhaps beside one that another submission's
    /// graph replays. What the vendors' libraries do then is unsupported or unknown.
    LooseCollective { plan: usize },
    /// The graph that a GPU made for plan `plan` lets event `event` of the grouped list start
    /// before event `first` has ended, although the plan puts `first` before it.
    Order { plan: usize, first: usize, event: usize },
    /// A capture failed, and the sides have ended.
    Graph(Fault),
}

} // verus!
}

verus! {

// ---------------------------------------------------------------- What a capture leaves as it was
/// **The captures at startup add graphs and nothing else**: each handle has every graph it had, its
/// log and its identity. The hosts and the arena are the same, and each GPU's row of the list only
/// grew.
#[verifier::opaque]
pub(super) open spec fn only_graphs<B: Backend>(
    s: (Sides<B>, Sides<B>),
    g: (NestedLists<RunGraph<B>>, NestedLists<RunGraph<B>>),
) -> bool {
    &&& s.1.arena() == s.0.arena() && s.1.sid() == s.0.sid() && s.1.hosts() == s.0.hosts()
    &&& s.1.devices().len() == s.0.devices().len() && g.1@.len() == g.0@.len()
    &&& forall|d: int|
        #![trigger s.0.devices()[d]]
        #![trigger s.1.devices()[d]]
        0 <= d < s.0.devices().len() ==> only_captured(
            s.0.devices()[d].view(),
            s.1.devices()[d].view(),
        )
    &&& forall|d: int| 0 <= d < g.0@.len() ==> (#[trigger] g.0@[d]).is_prefix_of(g.1@[d])
}

/// **Nothing was captured**: the session's list of graphs is unchanged, and so are each handle's
/// captures.
#[verifier::opaque]
spec fn no_graph<B: Backend>(
    s: (Sides<B>, Sides<B>),
    g: (NestedLists<RunGraph<B>>, NestedLists<RunGraph<B>>),
) -> bool {
    &&& g.1@ == g.0@ && s.1.devices().len() == s.0.devices().len()
    &&& forall|d: int|
        #![trigger s.0.devices()[d]]
        #![trigger s.1.devices()[d]]
        0 <= d < s.0.devices().len() ==> s.1.devices()[d].view().captured
            == s.0.devices()[d].view().captured
}

/// What each step of the capturing keeps: the sides are well formed, and `ok` says whether they are
/// live. The list has every handle's live graphs, and nothing but graphs was added.
spec fn capture_step_holds<B: Backend>(
    s: (Sides<B>, Sides<B>),
    g: (NestedLists<RunGraph<B>>, NestedLists<RunGraph<B>>),
    ok: bool,
) -> bool {
    &&& s.1.inv() && s.1.live() == ok
    &&& graphs_owned(g.1, s.1.devices())
    &&& only_graphs(s, g)
}

pub(super) proof fn lemma_only_same<B: Backend>(s: Sides<B>, g: NestedLists<RunGraph<B>>)
    ensures
        only_graphs((s, s), (g, g)),
{
    reveal(only_graphs);
    reveal(only_captured);
    reveal(same_handle);
}

/// `only_graphs` is transitive.
proof fn lemma_only_twice<B: Backend>(
    s: (Sides<B>, Sides<B>, Sides<B>),
    g: (NestedLists<RunGraph<B>>, NestedLists<RunGraph<B>>, NestedLists<RunGraph<B>>),
)
    requires
        only_graphs((s.0, s.1), (g.0, g.1)),
        only_graphs((s.1, s.2), (g.1, g.2)),
    ensures
        only_graphs((s.0, s.2), (g.0, g.2)),
{
    reveal(only_graphs);
    assert forall|d: int|
        #![trigger s.0.devices()[d]]
        #![trigger s.2.devices()[d]]
        0 <= d < s.0.devices().len() implies only_captured(
        s.0.devices()[d].view(),
        s.2.devices()[d].view(),
    ) by {
        let (v0, v1, v2) = (
            s.0.devices()[d].view(),
            s.1.devices()[d].view(),
            s.2.devices()[d].view(),
        );
        assert(only_captured(v0, v1) && only_captured(v1, v2));
        reveal(only_captured);
        reveal(same_handle);
    }
    assert forall|d: int| 0 <= d < g.0@.len() implies (#[trigger] g.0@[d]).is_prefix_of(
        g.2@[d],
    ) by {
        assert(g.0@[d].is_prefix_of(g.1@[d]) && g.1@[d].is_prefix_of(g.2@[d]));
    }
}

/// The parts of `only_graphs` that the lemmas of the group read, and that each handle keeps its
/// identity.
proof fn lemma_only_more<B: Backend>(
    s: (Sides<B>, Sides<B>),
    g: (NestedLists<RunGraph<B>>, NestedLists<RunGraph<B>>),
)
    requires
        only_graphs(s, g),
    ensures
        captured_more((s.0.devices(), s.1.devices()), g),
        s.1.devices().len() == s.0.devices().len(),
        forall|d: int|
            #![trigger s.0.devices()[d]]
            #![trigger s.1.devices()[d]]
            0 <= d < s.0.devices().len() ==> {
                let (v0, v1) = (s.0.devices()[d].view(), s.1.devices()[d].view());
                v1.sid == v0.sid && v1.device == v0.device && v1.number == v0.number
            },
{
    reveal(only_graphs);
    reveal(captured_more);
    reveal(only_captured);
    reveal(same_handle);
}

/// Packing a plan's launches on handle `d` adds nothing: the list still has every handle's live
/// graphs.
proof fn lemma_packed_only<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    d: int,
    g: NestedLists<RunGraph<B>>,
)
    requires
        0 <= d < s0.devices().len(),
        s1.devices().len() == s0.devices().len(),
        s1.arena() == s0.arena() && s1.sid() == s0.sid() && s1.hosts() == s0.hosts(),
        forall|d2: int|
            0 <= d2 < s0.devices().len() && d2 != d ==> #[trigger] s1.devices()[d2]
                == s0.devices()[d2],
        kept(s0.devices()[d].view(), s1.devices()[d].view(), true),
        graphs_owned(g, s0.devices()),
    ensures
        only_graphs((s0, s1), (g, g)),
        no_graph((s0, s1), (g, g)),
        graphs_owned(g, s1.devices()),
{
    reveal(kept);
    reveal(same_handle);
    assert(only_graphs((s0, s1), (g, g))) by {
        reveal(only_graphs);
        reveal(only_captured);
    }
    reveal(no_graph);
    reveal(graphs_owned);
    assert forall|d2: int| 0 <= d2 < s1.devices().len() implies graphs_listed(
        #[trigger] g@[d2],
        s1.devices()[d2].view(),
    ) by {
        assert(graphs_listed(g@[d2], s0.devices()[d2].view()));
        reveal(graphs_listed);
    }
}

/// **After a capture on handle `d`, the list has every handle's live graphs**: with the new graph
/// on it after Ok, and unchanged after Err.
proof fn lemma_captured_only<B: Backend>(
    s: (Sides<B>, Sides<B>),
    d: int,
    new: Option<RunGraph<B>>,
    g: (NestedLists<RunGraph<B>>, NestedLists<RunGraph<B>>),
)
    requires
        0 <= d < s.0.devices().len(),
        captured_on(s.0, s.1, d),
        lists_kept(s.0, s.1, d, new),
        graphs_owned(g.0, s.0.devices()),
        new matches Some(x) ==> g.1@ == g.0@.update(d, g.0@[d].push(x)),
        new is None ==> g.1@ == g.0@,
    ensures
        only_graphs(s, g),
        graphs_owned(g.1, s.1.devices()),
{
    assert(s.1.devices().len() == s.0.devices().len()) by {
        reveal(captured_on);
    }
    lemma_owned_after_capture(s.0, s.1, d, new, g.0, g.1);
    reveal(only_graphs);
    reveal(captured_on);
    lemma_only_same(s.0, g.0);
    assert forall|d2: int|
        #![trigger s.0.devices()[d2]]
        #![trigger s.1.devices()[d2]]
        0 <= d2 < s.0.devices().len() implies only_captured(
        s.0.devices()[d2].view(),
        s.1.devices()[d2].view(),
    ) by {
        if d2 != d {
            assert(s.1.devices()[d2] == s.0.devices()[d2]);
        }
    }
}

// ---------------------------------------------------------------- The slices of one plan
/// The slices `at` of plan `q` are captured: each is what `slice_made` says.
#[verifier::opaque]
spec fn slices_made<B: Backend>(
    raw: DeploymentData,
    q: int,
    devs: Seq<B>,
    graphs: NestedLists<RunGraph<B>>,
    x: PlanRuns,
    at: Seq<RunAt>,
) -> bool {
    forall|n: int| 0 <= n < at.len() ==> slice_made(raw, q, devs, graphs, x, #[trigger] at[n])
}

/// `slices_made` still holds after more captures.
proof fn lemma_slices_kept<B: Backend>(
    raw: DeploymentData,
    q: int,
    devs: (Seq<B>, Seq<B>),
    graphs: (NestedLists<RunGraph<B>>, NestedLists<RunGraph<B>>),
    x: PlanRuns,
    at: Seq<RunAt>,
)
    requires
        slices_made(raw, q, devs.0, graphs.0, x, at),
        captured_more(devs, graphs),
    ensures
        slices_made(raw, q, devs.1, graphs.1, x, at),
{
    reveal(slices_made);
    assert forall|n: int| 0 <= n < at.len() implies slice_made(
        raw,
        q,
        devs.1,
        graphs.1,
        x,
        #[trigger] at[n],
    ) by {
        let (a, d) = (at[n], at[n].dev as int);
        assert(slice_made(raw, q, devs.0, graphs.0, x, a));
        reveal(slice_made);
        reveal(captured_more);
        assert(graphs.0@[d].is_prefix_of(graphs.1@[d]));
        assert(graphs.1@[d][a.graph as int] == graphs.0@[d][a.graph as int]);
        graphs.0@[d][a.graph as int].lemma_kept(devs.0[d].view(), devs.1[d].view());
    }
}

/// Table `t` is plan `q`'s launches, packed for GPU `gpu` at the places of `x`.
#[verifier::opaque]
spec fn table_right<B: Backend>(
    raw: DeploymentData,
    q: int,
    x: PlanRuns,
    t: PackedLaunches<B>,
    gpu: u64,
) -> bool {
    let pe = x.events.events@;
    &&& t.len() == pe.len() && t.device() == DeviceId(gpu as nat) && t.spec_bases() == x.places@
    &&& forall|i: int|
        0 <= i < pe.len() && (#[trigger] pe[i]).doing is Launch ==> t.launches(i) == event_data(
            raw,
            q,
            pe[i].unit as int,
            pe[i].local as int,
        ).launches@
}

/// An entry is on GPU `gpu` exactly if its row says so.
proof fn lemma_on_gpu(p: PlanEvent, gpu: u64)
    ensures
        on_gpu(p, DeviceId(gpu as nat)) <==> p.owner == PlanOwner::Device(gpu),
{
    reveal(on_gpu);
    lemma_event_parts(arbitrary(), 0, 0, 0, p.owner);
}

/// The calls of a graph that was captured from table `t` are those of the plan's launches. They are
/// right for every record that has the table's buffers in place.
proof fn lemma_calls_made<B: Backend>(
    raw: DeploymentData,
    q: int,
    x: PlanRuns,
    t: PackedLaunches<B>,
    gpu: u64,
    a: RunAt,
    g: RunGraph<B>,
)
    requires
        table_right(raw, q, x, t, gpu),
        plan_run(x.events.events@, gpu, a.lo as int, a.hi as int),
        captured_from(t, a.lo as int, g.run()),
        g.run().len() == a.hi - a.lo,
    ensures
        calls_packed(
            raw,
            q,
            x.events.events@,
            x.places@,
            a.lo as int,
            g.run(),
            DeviceId(gpu as nat),
        ),
{
    let (pe, run, dev) = (x.events.events@, g.run(), DeviceId(gpu as nat));
    lemma_plan_run(pe, gpu, a.lo as int, a.hi as int);
    reveal(calls_packed);
    assert forall|j: int| 0 <= j < run.len() implies {
        let ls = launch_denotations(
            event_data(raw, q, pe[a.lo + j].unit as int, pe[a.lo + j].local as int).launches@,
        );
        &&& (#[trigger] run[j]).ix == launches_on(ls, dev)
        &&& forall|f: InvocationFrame, m: Mem|
            places_kept(x.places@, f.bases@) && params_fit(raw.plans@[q].frame, frame_args(f))
                ==> #[trigger] packs(ls, dev, frame_args(f), m, run[j].calls)
    } by {
        reveal(table_right);
        reveal(captured_from);
        reveal(places_kept);
        reveal(bases_included);
        assert(pe[a.lo + j].doing is Launch);
    }
}

/// **The slice of a run that was just captured** on GPU `gpu`, handle `a.dev`, is made
/// (`slice_made`).
proof fn lemma_slice_made<B: Backend>(
    plan: (DeploymentData, int),
    devs: Seq<B>,
    graphs: NestedLists<RunGraph<B>>,
    x: PlanRuns,
    of: (PackedLaunches<B>, u64),
    a: RunAt,
)
    requires
        a.dev < devs.len() && a.dev < graphs@.len() && a.graph < graphs@[a.dev as int].len(),
        devs[a.dev as int].view().device == DeviceId(of.1 as nat),
        table_right(plan.0, plan.1, x, of.0, of.1),
        plan_run(x.events.events@, of.1, a.lo as int, a.hi as int),
        graphs@[a.dev as int][a.graph as int].of(devs[a.dev as int].view()),
        graphs@[a.dev as int][a.graph as int].run().len() == a.hi - a.lo,
        captured_from(of.0, a.lo as int, graphs@[a.dev as int][a.graph as int].run()),
        keeps_plan(
            plan.0,
            plan.1,
            x.events.events@,
            a.lo as int,
            (a.hi - a.lo) as nat,
            graphs@[a.dev as int][a.graph as int].before(),
        ),
        a.last == forall|i: int|
            a.hi <= i < x.events.events@.len() ==> (#[trigger] x.events.events@[i]).owner
                != PlanOwner::Device(of.1),
    ensures
        slice_made(plan.0, plan.1, devs, graphs, x, a),
{
    let (pe, dev) = (x.events.events@, DeviceId(of.1 as nat));
    lemma_plan_run(pe, of.1, a.lo as int, a.hi as int);
    lemma_calls_made(plan.0, plan.1, x, of.0, of.1, a, graphs@[a.dev as int][a.graph as int]);
    assert forall|i: int| 0 <= i < pe.len() implies (on_gpu(#[trigger] pe[i], dev) <==> pe[i].owner
        == PlanOwner::Device(of.1)) by {
        lemma_on_gpu(pe[i], of.1);
    }
    assert(a.last == forall|i: int| a.hi <= i < pe.len() ==> !on_gpu(#[trigger] pe[i], dev)) by {
        if !a.last {
            let i = choose|i: int|
                a.hi <= i < pe.len() && (#[trigger] pe[i]).owner == PlanOwner::Device(of.1);
            assert(on_gpu(pe[i], dev));
        }
    }
    reveal(slice_made);
}

/// **After a run was captured, its graph listed and its slice inserted**, the list has every
/// handle's live graphs, and every slice is captured.
proof fn lemma_slice_added<B: Backend>(
    plan: (DeploymentData, int),
    s: (Sides<B>, Sides<B>),
    g: (NestedLists<RunGraph<B>>, NestedLists<RunGraph<B>>),
    of: (PlanRuns, PackedLaunches<B>, u64),
    new: RunGraph<B>,
    a: RunAt,
    at: (Seq<RunAt>, Seq<RunAt>),
)
    requires
        a.dev < s.0.devices().len() && a.graph == g.0@[a.dev as int].len(),
        s.0.devices()[a.dev as int].view().device == DeviceId(of.2 as nat),
        captured_on(s.0, s.1, a.dev as int),
        lists_kept(s.0, s.1, a.dev as int, Some(new)),
        graphs_owned(g.0, s.0.devices()),
        g.1@ == g.0@.update(a.dev as int, g.0@[a.dev as int].push(new)),
        table_right(plan.0, plan.1, of.0, of.1, of.2),
        plan_run(of.0.events.events@, of.2, a.lo as int, a.hi as int),
        new.of(s.1.devices()[a.dev as int].view()),
        new.run().len() == a.hi - a.lo,
        captured_from(of.1, a.lo as int, new.run()),
        keeps_plan(
            plan.0,
            plan.1,
            of.0.events.events@,
            a.lo as int,
            (a.hi - a.lo) as nat,
            new.before(),
        ),
        a.last == forall|i: int|
            a.hi <= i < of.0.events.events@.len() ==> (#[trigger] of.0.events.events@[i]).owner
                != PlanOwner::Device(of.2),
        slices_made(plan.0, plan.1, s.0.devices(), g.0, of.0, at.0),
        put_in(at.0, at.1, a),
    ensures
        only_graphs(s, g),
        graphs_owned(g.1, s.1.devices()),
        slices_made(plan.0, plan.1, s.1.devices(), g.1, of.0, at.1),
{
    let (devs, d) = (s.1.devices(), a.dev as int);
    lemma_captured_only(s, d, Some(new), g);
    lemma_only_more(s, g);
    lemma_slices_kept(plan.0, plan.1, (s.0.devices(), devs), g, of.0, at.0);
    assert(g.1@.len() == devs.len()) by {
        reveal(graphs_owned);
    }
    assert(g.1@[d][a.graph as int] == new);
    lemma_slice_made(plan, devs, g.1, of.0, (of.1, of.2), a);
    reveal(slices_made);
    let now = at.1;
    let n = choose|n: int| 0 <= n <= at.0.len() && now == #[trigger] at.0.insert(n, a);
    assert forall|m: int| 0 <= m < now.len() implies slice_made(
        plan.0,
        plan.1,
        devs,
        g.1,
        of.0,
        #[trigger] now[m],
    ) by {
        if m < n {
            assert(now[m] == at.0[m]);
        } else if m > n {
            assert(now[m] == at.0[m - 1]);
        }
    }
}

/// `now` is `was` with `a` inserted at some index.
spec fn put_in(was: Seq<RunAt>, now: Seq<RunAt>, a: RunAt) -> bool {
    exists|n: int| 0 <= n <= was.len() && now == #[trigger] was.insert(n, a)
}

/// Inserts slice `a` into `at`, by its first event.
fn put(at: &mut Vec<RunAt>, a: RunAt)
    ensures
        put_in(old(at)@, final(at)@, a),
{
    let mut n = at.len();
    while n > 0 && at[n - 1].lo > a.lo
        invariant
            n <= at@.len(),
            at@ == old(at)@,
        decreases n,
    {
        n -= 1;
    }
    at.insert(n, a);
}

/// Whether the slices `at` are in order.
fn in_order(at: &[RunAt]) -> (r: bool)
    ensures
        r ==> forall|k: int|
            0 <= k && k + 1 < at@.len() ==> (#[trigger] at@[k]).hi <= at@[k + 1].lo,
{
    let mut n: usize = 1;
    while n < at.len()
        invariant
            1 <= n,
            forall|k: int|
                0 <= k && k + 1 < n && k + 1 < at@.len() ==> (#[trigger] at@[k]).hi <= at@[k
                    + 1].lo,
        decreases at@.len() - n,
    {
        if at[n - 1].hi > at[n].lo {
            return false;
        }
        n += 1;
    }
    true
}

/// Whether plan `q` has unit `u` and the unit has no collective, so that a launch of it may be
/// submitted by itself.
fn may_go_alone(d: &DeploymentData, q: usize, u: usize) -> (r: bool)
    requires
        input_bounds_ok(*d) && q < d.plans@.len(),
    ensures
        r ==> !joins(contract_at(*d, q as int, u as int)),
{
    if u >= d.plans[q].units.len() {
        return false;
    }
    proof {
        lemma_bounds_unit(*d, q as int, u as int);
    }
    let k = d.plans[q].units[u].contract.0;
    let nk = d.contracts.len();
    assert(k < nk as u64);
    !joins_x(&d.contracts[k as usize])
}

/// **Whether plan `q`'s list `pe` may be submitted in the pieces `at`** (`pieces_in`), and with
/// every launch in one of them if not `loose`.
fn may_go(d: &DeploymentData, q: usize, pe: &[PlanEvent], at: &[RunAt], loose: bool) -> (r: bool)
    requires
        input_bounds_ok(*d) && q < d.plans@.len(),
    ensures
        r ==> pieces_in(*d, q as int, pe@, at@) && (loose || launches_in(pe@, at@)),
{
    if !in_order(at) {
        return false;
    }
    let mut c: usize = 0;
    let mut i: usize = 0;
    while i < pe.len()
        invariant
            input_bounds_ok(*d) && q < d.plans@.len(),
            i <= pe@.len(),
            c <= at@.len(),
            forall|j: int|
                0 <= j < i && (#[trigger] pe@[j]).doing is Launch && !in_slice(at@, j) ==> !joins(
                    contract_at(*d, q as int, pe@[j].unit as int),
                ),
            loose || forall|j: int|
                0 <= j < i && (#[trigger] pe@[j]).doing is Launch ==> in_slice(at@, j),
        decreases pe@.len() - i,
    {
        while c < at.len() && at[c].hi <= i
            invariant
                c <= at@.len(),
            decreases at@.len() - c,
        {
            c += 1;
        }
        if matches!(pe[i].doing, Doing::Launch { .. }) {
            if c < at.len() && at[c].lo <= i {
                assert(in_slice(at@, i as int)) by {
                    reveal(in_slice);
                }
            } else if !loose || !may_go_alone(d, q, pe[i].unit) {
                return false;
            }
        }
        i += 1;
    }
    proof {
        reveal(pieces_in);
        reveal(launches_in);
        reveal(in_slice);
    }
    true
}

// ---------------------------------------------------------------- The captures
/// Whether launches of plan `q` may run at one time in its graphs: a record of it runs steps, and
/// at most `most_tokens` of them (`PathSizes::side_by_side_tokens`). It changes only how fast the
/// graph is: whatever the answer, the graph keeps the plan's order.
fn may_overlap(
    d: &DeploymentData,
    q: usize,
    params: Option<&InvocationParams>,
    most_tokens: u64,
) -> (r: bool)
    requires
        q < d.plans@.len(),
{
    let ranges = &d.plans[q].frame.params;
    match params {
        Some(p) if p.names.steps < ranges.len() as u64 => {
            let most = ranges[p.names.steps as usize].1;
            0 < most && most as u64 <= most_tokens
        },
        _ => false,
    }
}

/// **What the events `lo..hi` of a plan's list `pe` need of each other in their graph.** Where the
/// plan's launches may run at one time (`plan.3`), each needs the earlier ones that the plan puts
/// before it. Elsewhere each needs every earlier one, so the graph is a chain.
fn needs_of_run(
    plan: (&DeploymentData, usize, &PlanClocks, bool),
    pe: &[PlanEvent],
    lo: usize,
    hi: usize,
) -> (r: Ragged<usize>)
    requires
        plan.1 < plan.0.plans@.len() && plan.2.right(plan.0.plans@[plan.1 as int].units@),
        lo <= hi <= pe@.len(),
    ensures
        r@.len() == hi - lo,
        needs_right(*plan.0, plan.1 as int, pe@, lo as int, r),
{
    if plan.3 {
        return run_needs(plan.0, plan.1, pe, lo, hi, plan.2);
    }
    let r = all_earlier(hi - lo);
    proof {
        lemma_all_needed(*plan.0, plan.1 as int, pe@, lo as int, r);
    }
    r
}

/// **Captures one run** of plan `q` on GPU `spec_packing_handle.1`, handle `spec_packing_handle.0`,
/// from the table `of.1`. The graph is put on `graphs` at once, and its slice into `at`. A run that
/// is not to be captured adds no slice: its launches are submitted by themselves. `Err`: the
/// capture failed, so the sides have ended, or its graph does not keep the plan's order. That graph
/// is put on `graphs` too, for the teardown, and gets no slice.
fn capture_slice<B: Backend>(
    plan: (&DeploymentData, usize, &PlanClocks, bool),
    sides: &mut Sides<B>,
    on: (usize, u64),
    of: (&PlanRuns, &PackedLaunches<'_, B>),
    run: PlanRun,
    graphs: &mut NestedLists<RunGraph<B>>,
    at: &mut Vec<RunAt>,
) -> (r: Result<(), NotCaptured>)
    requires
        old(sides).inv() && old(sides).live(),
        graphs_owned(*old(graphs), old(sides).devices()),
        on.0 < old(sides).devices().len(),
        old(sides).devices()[on.0 as int].view().device == DeviceId(on.1 as nat),
        table_right(*plan.0, plan.1 as int, *of.0, *of.1, on.1),
        ({
            let v = old(sides).devices()[on.0 as int].view();
            of.1.spec_packing_handle() == (v.sid, v.device, v.number)
        }),
        plan.1 < plan.0.plans@.len() && plan.2.right(plan.0.plans@[plan.1 as int].units@),
        plan_run(of.0.events.events@, on.1, run.lo as int, run.hi as int),
        slices_made(*plan.0, plan.1 as int, old(sides).devices(), *old(graphs), *of.0, old(at)@),
    ensures
        capture_step_holds(
            (*old(sides), *final(sides)),
            (*old(graphs), *final(graphs)),
            !(r matches Err(NotCaptured::Graph(_))),
        ),
        slices_made(
            *plan.0,
            plan.1 as int,
            final(sides).devices(),
            *final(graphs),
            *of.0,
            final(at)@,
        ),
{
    let (d, gpu) = on;
    let (x, t) = of;
    let ghost (s0, g0, a0) = (*sides, *graphs, at@);
    let (lo, hi) = (run.lo, run.hi);
    proof {
        lemma_only_same(s0, g0);
        lemma_plan_run(x.events.events@, gpu, lo as int, hi as int);
        assert(t.len() == x.events.events@.len() && t.device() == DeviceId(gpu as nat)) by {
            reveal(table_right);
        }
        assert(graphs@.len() == sides.devices().len()) by {
            reveal(graphs_owned);
        }
        graphs.lemma_list_len_fits();
    }
    let Some(graph) = graphs.list_len(d) else {
        return Ok(());
    };
    let needs = needs_of_run(plan, x.events.events.as_slice(), lo, hi);
    let asked = needs.as_ref();
    let ghost needed = asked;
    let captured = match capture_run(sides, d, t, gpu, run, asked) {
        Ok(Some(c)) => c,
        Ok(None) => return Ok(()),
        Err(f) => {
            proof {
                lemma_captured_only((s0, *sides), d as int, None, (g0, *graphs));
                lemma_only_more((s0, *sides), (g0, *graphs));
                lemma_slices_kept(
                    *plan.0,
                    plan.1 as int,
                    (s0.devices(), sides.devices()),
                    (g0, *graphs),
                    *x,
                    a0,
                );
            }
            return Err(NotCaptured::Graph(f));
        },
    };
    let ghost new = captured.graph;
    let lost = captured.lost;
    let row = d;
    if graphs.push(row, captured.graph).is_err() {
        proof {
            assert(false);
        }
    }
    if let Some((first, event)) = lost {
        proof {
            lemma_captured_only((s0, *sides), d as int, Some(new), (g0, *graphs));
            lemma_only_more((s0, *sides), (g0, *graphs));
            lemma_slices_kept(
                *plan.0,
                plan.1 as int,
                (s0.devices(), sides.devices()),
                (g0, *graphs),
                *x,
                a0,
            );
        }
        // Both are places in the run, which begins at `lo`.
        return Err(NotCaptured::Order(lo.saturating_add(first), lo.saturating_add(event)));
    }
    let a = RunAt { lo, hi, dev: d, graph, last: owner_ends(x.events.events.as_slice(), gpu, hi) };
    put(at, a);
    proof {
        lemma_needs_kept(
            *plan.0,
            plan.1 as int,
            x.events.events@,
            lo as int,
            needs,
            needed,
            new.before(),
        );
        lemma_slice_added(
            (*plan.0, plan.1 as int),
            (s0, *sides),
            (g0, *graphs),
            (*x, *t, gpu),
            new,
            a,
            (a0, at@),
        );
    }
    Ok(())
}

/// Why the runs of one plan were not captured, without the plan's number.
enum NotCaptured {
    /// The GPU refuses the launches of this event of the grouped list, even in a whole record.
    Refused(usize, Fault),
    /// A capture failed, and the sides have ended.
    Graph(Fault),
    /// A graph does not keep the plan's order: the event of the grouped list that has to come
    /// first, and the one that may start before it has ended.
    Order(usize, usize),
}

/// **Captures plan `q`'s runs on one GPU**, `spec_packing_handle.1`, handle
/// `spec_packing_handle.0`: packs its launches `of.1` once, then captures each run. `of.2` is a
/// whole record of the plan.
fn capture_gpu<B: Backend>(
    plan: (&DeploymentData, usize, &PlanClocks, bool),
    sides: &mut Sides<B>,
    on: (usize, u64),
    of: (&PlanRuns, &[&[LaunchData]], &InvocationFrame),
    graphs: &mut NestedLists<RunGraph<B>>,
    at: &mut Vec<RunAt>,
) -> (r: Result<(), NotCaptured>)
    requires
        old(sides).inv() && old(sides).live(),
        graphs_owned(*old(graphs), old(sides).devices()),
        on.0 < old(sides).devices().len(),
        old(sides).devices()[on.0 as int].view().device == DeviceId(on.1 as nat),
        plan.1 < plan.0.plans@.len() && plan.2.right(plan.0.plans@[plan.1 as int].units@),
        launches_listed(*plan.0, plan.1 as int, of.0.events.events@, of.1@),
        slices_made(*plan.0, plan.1 as int, old(sides).devices(), *old(graphs), *of.0, old(at)@),
    ensures
        capture_step_holds(
            (*old(sides), *final(sides)),
            (*old(graphs), *final(graphs)),
            !(r matches Err(NotCaptured::Graph(_))),
        ),
        slices_made(
            *plan.0,
            plan.1 as int,
            final(sides).devices(),
            *final(graphs),
            *of.0,
            final(at)@,
        ),
{
    let (d, gpu) = on;
    let (x, launches, whole) = of;
    let pe = x.events.events.as_slice();
    let ghost (s0, g0) = (*sides, *graphs);
    proof {
        reveal(launches_listed);
    }
    let packed_once = sides.pack_once(d, launches, copy_bases(x.places.as_slice()), whole);
    proof {
        lemma_packed_only(s0, *sides, d as int, g0);
        lemma_only_more((s0, *sides), (g0, g0));
        lemma_slices_kept(
            *plan.0,
            plan.1 as int,
            (s0.devices(), sides.devices()),
            (g0, g0),
            *x,
            at@,
        );
    }
    let t = match packed_once {
        Ok(t) => t,
        Err((event, fault)) => return Err(NotCaptured::Refused(event, fault)),
    };
    proof {
        assert(table_right(*plan.0, plan.1 as int, *x, t, gpu)) by {
            reveal(table_right);
        }
    }
    let mut packed: Vec<bool> = Vec::with_capacity(pe.len());
    let mut i: usize = 0;
    while i < pe.len()
        invariant
            i <= pe@.len(),
            packed@.len() == i,
            t.len() == pe@.len(),
        decreases pe@.len() - i,
    {
        packed.push(t.packed(i).is_some());
        i += 1;
    }
    let mut runs = runs_on(pe, gpu, packed.as_slice());
    // The last run first; `put` inserts each by its first event.
    while let Some(run) = runs.pop()
        invariant
            s0 == *old(sides) && g0 == *old(graphs),
            capture_step_holds((s0, *sides), (g0, *graphs), true),
            d < sides.devices().len() && plan.1 < plan.0.plans@.len() && plan.2.right(
                plan.0.plans@[plan.1 as int].units@,
            ),
            sides.devices()[d as int].view().device == DeviceId(gpu as nat),
            table_right(*plan.0, plan.1 as int, *x, t, gpu),
            t.spec_packing_handle() == (
                sides.devices()[d as int].view().sid,
                sides.devices()[d as int].view().device,
                sides.devices()[d as int].view().number,
            ),
            x == of.0 && pe@ == x.events.events@,
            forall|k: int|
                0 <= k < runs@.len() ==> run_packed(pe@, gpu, packed@, #[trigger] runs@[k]),
            slices_made(*plan.0, plan.1 as int, sides.devices(), *graphs, *x, at@),
        decreases runs@.len(),
    {
        let ghost (s1, g1) = (*sides, *graphs);
        proof {
            lemma_run_packed(pe@, gpu, packed@, run);
        }
        let r = capture_slice(plan, sides, (d, gpu), (x, &t), run, graphs, at);
        proof {
            lemma_only_more((s1, *sides), (g1, *graphs));
            lemma_only_twice((s0, s1, *sides), (g0, g1, *graphs));
        }
        r?;
    }
    Ok(())
}

/// **Captures every run of plan `q` on every GPU**: handle `d` belongs to GPU `gpus[d]`. `Ok`: the
/// slices of a record of the plan, in order, or none if its list may not be submitted in them
/// (`may_go`). Every GPU is asked to pack its launches, so a launch that a GPU never takes is found
/// whatever the others do.
fn capture_plan<B: Backend>(
    plan: (&DeploymentData, usize, bool),
    sides: &mut Sides<B>,
    gpus: &[u64],
    of: (&PlanRuns, &[&[LaunchData]], &InvocationFrame),
    graphs: &mut NestedLists<RunGraph<B>>,
) -> (r: Result<Vec<RunAt>, NotCaptured>)
    requires
        old(sides).inv() && old(sides).live(),
        graphs_owned(*old(graphs), old(sides).devices()),
        gpus_are(gpus@, old(sides).devices()),
        input_bounds_ok(*plan.0) && plan.1 < plan.0.plans@.len(),
        launches_listed(*plan.0, plan.1 as int, of.0.events.events@, of.1@),
    ensures
        capture_step_holds(
            (*old(sides), *final(sides)),
            (*old(graphs), *final(graphs)),
            !(r matches Err(NotCaptured::Graph(_))),
        ),
        r matches Ok(at) ==> at@.len() > 0 ==> {
            &&& slices_made(
                *plan.0,
                plan.1 as int,
                final(sides).devices(),
                *final(graphs),
                *of.0,
                at@,
            )
            &&& pieces_in(*plan.0, plan.1 as int, of.0.events.events@, at@) && (of.0.loose
                || launches_in(of.0.events.events@, at@))
        },
{
    let ghost (s0, g0) = (*sides, *graphs);
    let mut at: Vec<RunAt> = Vec::new();
    let clocks = PlanClocks::of(plan.0, plan.1);
    let ghost raw = (*plan.0, plan.1 as int);
    let mut d: usize = 0;
    proof {
        lemma_only_same(s0, g0);
        reveal(slices_made);
        reveal(gpus_are);
    }
    while d < gpus.len()
        invariant
            s0 == *old(sides) && g0 == *old(graphs),
            capture_step_holds((s0, *sides), (g0, *graphs), true),
            gpus_are(gpus@, sides.devices()),
            raw == (*plan.0, plan.1 as int) && plan.1 < plan.0.plans@.len() && clocks.right(
                plan.0.plans@[plan.1 as int].units@,
            ),
            launches_listed(raw.0, raw.1, of.0.events.events@, of.1@),
            slices_made(raw.0, raw.1, sides.devices(), *graphs, *of.0, at@),
        decreases gpus@.len() - d,
    {
        let ghost (s1, g1) = (*sides, *graphs);
        proof {
            reveal(gpus_are);
        }
        let r = capture_gpu(
            (plan.0, plan.1, &clocks, plan.2),
            sides,
            (d, gpus[d]),
            of,
            graphs,
            &mut at,
        );
        proof {
            lemma_only_more((s1, *sides), (g1, *graphs));
            lemma_only_twice((s0, s1, *sides), (g0, g1, *graphs));
        }
        r?;
        d += 1;
    }
    if !may_go(plan.0, plan.1, of.0.events.events.as_slice(), at.as_slice(), of.0.loose) {
        return Ok(Vec::new());
    }
    Ok(at)
}

/// **Asks every GPU to accept the launches of an eager plan**, and captures nothing: handle `d`
/// belongs to GPU `gpus[d]`. `of.1` are the launches of each event of the plan's list `of.0`, which
/// has the buffers that no record moves, and `of.2` is a whole record of the plan. `Err`: the first
/// event whose launches a GPU accepts in no record, and that GPU's fault.
fn check_eager_launches<B: Backend>(
    sides: &mut Sides<B>,
    gpus: &[u64],
    of: (&PlanRuns, &[&[LaunchData]], &InvocationFrame),
    graphs: Ghost<NestedLists<RunGraph<B>>>,
) -> (r: Result<(), (usize, Fault)>)
    requires
        old(sides).inv() && old(sides).live(),
        graphs_owned(graphs@, old(sides).devices()),
        gpus_are(gpus@, old(sides).devices()),
    ensures
        capture_step_holds((*old(sides), *final(sides)), (graphs@, graphs@), true),
        no_graph((*old(sides), *final(sides)), (graphs@, graphs@)),
{
    let ghost (s0, g) = (*sides, graphs@);
    let mut d: usize = 0;
    proof {
        lemma_only_same(s0, g);
        reveal(no_graph);
        reveal(gpus_are);
    }
    while d < gpus.len()
        invariant
            s0 == *old(sides) && g == graphs@,
            capture_step_holds((s0, *sides), (g, g), true),
            no_graph((s0, *sides), (g, g)),
            gpus@.len() == sides.devices().len(),
        decreases gpus@.len() - d,
    {
        let ghost s1 = *sides;
        let taken = sides.pack_once(d, of.1, copy_bases(of.0.places.as_slice()), of.2);
        proof {
            lemma_packed_only(s1, *sides, d as int, g);
            lemma_only_twice((s0, s1, *sides), (g, g, g));
            reveal(no_graph);
        }
        taken?;
        d += 1;
    }
    Ok(())
}

// ---------------------------------------------------------------- One plan
/// Handle `d` belongs to GPU `gpus[d]`.
#[verifier::opaque]
spec fn gpus_are<B: Backend>(gpus: Seq<u64>, devs: Seq<B>) -> bool {
    gpus.len() == devs.len() && forall|d: int|
        #![trigger gpus[d]]
        #![trigger devs[d]]
        0 <= d < devs.len() ==> devs[d].view().device == DeviceId(gpus[d] as nat)
}

/// `ls` has all launches of each launch event of plan `q`'s list `pe`.
#[verifier::opaque]
spec fn launches_listed(
    raw: DeploymentData,
    q: int,
    pe: Seq<PlanEvent>,
    ls: Seq<&[LaunchData]>,
) -> bool {
    ls.len() == pe.len() && forall|i: int|
        #![trigger pe[i]]
        #![trigger ls[i]]
        0 <= i < pe.len() && pe[i].doing is Launch ==> ls[i]@ == event_data(
            raw,
            q,
            pe[i].unit as int,
            pe[i].local as int,
        ).launches@
}

/// All launches of each event of `pe`, and none for an event that launches nothing. `Err`: the
/// event with a number out of range.
fn launches_of<'d>(d: &'d DeploymentData, q: usize, pe: &[PlanEvent]) -> (r: Result<
    Vec<&'d [LaunchData]>,
    usize,
>)
    requires
        q < d.plans@.len(),
    ensures
        r matches Ok(ls) ==> launches_listed(*d, q as int, pe@, ls@),
{
    let mut out: Vec<&'d [LaunchData]> = Vec::with_capacity(pe.len());
    let mut i: usize = 0;
    let units = d.plans[q].units.as_slice();
    while i < pe.len()
        invariant
            q < d.plans@.len() && units@ == d.plans@[q as int].units@,
            i <= pe@.len(),
            out@.len() == i,
            forall|j: int|
                #![trigger pe@[j]]
                #![trigger out@[j]]
                0 <= j < i && pe@[j].doing is Launch ==> out@[j]@ == event_data(
                    *d,
                    q as int,
                    pe@[j].unit as int,
                    pe@[j].local as int,
                ).launches@,
        decreases pe@.len() - i,
    {
        let p = &pe[i];
        if let Doing::Launch { .. } = p.doing {
            if p.unit >= units.len() {
                return Err(i);
            }
            let c = units[p.unit].contract.0;
            if c >= d.contracts.len() as u64 {
                return Err(i);
            }
            let events = d.contracts[c as usize].events.as_slice();
            if p.local >= events.len() {
                return Err(i);
            }
            proof {
                lemma_event_parts(*d, q as int, p.unit as int, p.local as int, p.owner);
            }
            out.push(events[p.local].launches.as_slice());
        } else {
            out.push(&[]);
        }
        i += 1;
    }
    proof {
        reveal(launches_listed);
    }
    Ok(out)
}

/// A copy of the plan's events, without its reads, which are no part of the list.
fn copy_plan_events(pe: &PlanEvents) -> (r: PlanEvents)
    ensures
        r.events@ == pe.events@,
{
    let mut events: Vec<PlanEvent> = Vec::with_capacity(pe.events.len());
    let mut i: usize = 0;
    while i < pe.events.len()
        invariant
            i <= pe.events@.len(),
            events@ == pe.events@.take(i as int),
        decreases pe.events@.len() - i,
    {
        events.push(pe.events[i]);
        proof {
            assert(events@ =~= pe.events@.take(i + 1));
        }
        i += 1;
    }
    proof {
        assert(events@ =~= pe.events@);
    }
    PlanEvents { events, reads: Vec::new() }
}

/// Whether the plan launches anything.
fn any_launch(pe: &[PlanEvent]) -> (r: bool) {
    let mut i: usize = 0;
    while i < pe.len()
        decreases pe@.len() - i,
    {
        if let Doing::Launch { .. } = pe[i].doing {
            return true;
        }
        i += 1;
    }
    false
}

/// The buffers of `bases` that are on a GPU, in their order. No record moves them.
fn on_gpus(d: &DeploymentData, bases: &[(u64, u64, u64)]) -> (r: Vec<(u64, u64, u64)>)
    requires
        forall|b: int| 0 <= b < bases@.len() ==> (#[trigger] bases@[b]).0 == b,
    ensures
        places_once(r@),
{
    let mut out: Vec<(u64, u64, u64)> = Vec::with_capacity(bases.len());
    let mut i: usize = 0;
    while i < bases.len()
        invariant
            forall|b: int| 0 <= b < bases@.len() ==> (#[trigger] bases@[b]).0 == b,
            forall|j: int| 0 <= j < out@.len() ==> (#[trigger] out@[j]).0 < i,
            forall|j: int, k: int|
                0 <= j < k < out@.len() ==> (#[trigger] out@[j]).0 < (#[trigger] out@[k]).0,
        decreases bases@.len() - i,
    {
        if !is_host_row(d, bases[i].1) {
            out.push(bases[i]);
        }
        i += 1;
    }
    proof {
        reveal(places_once);
    }
    out
}

/// A copy of `ps`.
pub(super) fn copy_bases(ps: &[(u64, u64, u64)]) -> (r: Vec<(u64, u64, u64)>)
    ensures
        r@ == ps@,
{
    let mut out: Vec<(u64, u64, u64)> = Vec::with_capacity(ps.len());
    let mut i: usize = 0;
    while i < ps.len()
        invariant
            i <= ps@.len(),
            out@ == ps@.take(i as int),
        decreases ps@.len() - i,
    {
        out.push(ps[i]);
        proof {
            assert(out@ =~= ps@.take(i + 1));
        }
        i += 1;
    }
    proof {
        assert(out@ =~= ps@);
    }
    out
}

/// The list of opened plan `q`: the plan's events except the host's reads, with its fills and
/// uploads paired.
#[verifier::opaque]
spec fn plan_events_match<U>(raw: DeploymentData, q: int, p: PlanOpened<U>) -> bool {
    let pe = p.spec_events().events@;
    events_match(raw, q, p.spec_plan_host_reads(), pe) && pairs_ok(pe) && one_fill_owner(pe)
}

/// **Every plan's own list is right** (`plan_events_match`). It follows from `plans_opened`
/// ([`lemma_plans_listed`]).
#[verifier::opaque]
pub(super) closed spec fn all_plan_events_match<U>(raw: DeploymentData, o: OpenedPlans<U>) -> bool {
    o.spec_plans().len() == raw.plans@.len() && forall|q: int|
        0 <= q < raw.plans@.len() ==> plan_events_match(raw, q, #[trigger] o.spec_plans()[q])
}

/// Verified startup checked `all_plan_events_match`.
pub(super) proof fn lemma_plans_listed<
    'a,
    F: CheckpointFormat,
    L: SessionLibrary,
    B: Backend,
    K: HostKernel<B>,
>(
    o: OpenedPlans<K::Unit>,
    v: VerifiedDeployment<'a, L>,
    k: K,
    load: int,
    ck: (Seq<CheckpointFile<F>>, Seq<[u8; 32]>),
    leaves: (LinksV, LeafShapes),
)
    requires
        plans_opened::<F, L, B, K>(o, v, k, load, ck, leaves),
    ensures
        all_plan_events_match(v.raw(), o),
{
    reveal(plans_opened);
    reveal(all_plan_events_match);
    assert forall|q: int| 0 <= q < v.raw().plans@.len() implies plan_events_match(
        v.raw(),
        q,
        #[trigger] o.spec_plans()[q],
    ) by {
        assert(plan_opened::<L, B, K>(o.spec_plans()[q], v, k, leaves.0, o.spec_hosts(), q));
        reveal(plan_opened);
        reveal(plan_events_match);
    }
}

/// The plan's reads of exit facts and its own list, as `plan_captured` takes them.
spec fn own_of<U>(p: PlanOpened<U>) -> (Seq<PlanRead>, Seq<PlanEvent>) {
    (p.spec_plan_host_reads(), p.spec_events().events@)
}

/// Plan `q`'s list with each GPU's launches together. Every other event keeps its index.
fn grouped<U>(d: &DeploymentData, q: usize, plan: &PlanOpened<U>) -> (r: PlanEvents)
    requires
        q < d.plans@.len(),
        plan_events_match(*d, q as int, *plan),
    ensures
        list_grouped(
            *d,
            q as int,
            plan.spec_plan_host_reads(),
            plan.spec_events().events@,
            r.events@,
        ),
{
    proof {
        reveal(plan_events_match);
    }
    let r = by_gpu(d, q, Ghost(plan.spec_plan_host_reads()), copy_plan_events(plan.events()));
    proof {
        lemma_rest_kept(plan.spec_events().events@, r.events@);
        reveal(list_grouped);
    }
    r
}

/// **Plan `q`'s graphs on every GPU**, and how its records replay. An eager plan gets no graph,
/// whatever the result. `of`: the plan's number `q`, whether no record of it may be submitted
/// launch by launch, and whether launches of it may run at one time in a graph. If no record may be
/// submitted so, a plan that gets no slice is refused. A plan that is to be captured and has a
/// collective is refused then too.
fn capture_one<U, B: Backend>(
    d: &DeploymentData,
    of: (usize, bool, bool),
    plan: &PlanOpened<U>,
    homes: &SessionAllocations,
    gpus: &[u64],
    sides: &mut Sides<B>,
    graphs: &mut NestedLists<RunGraph<B>>,
) -> (r: Result<PlanRuns, PlansNotCaptured>)
    requires
        input_bounds_ok(*d) && of.0 < d.plans@.len(),
        plan_events_match(*d, of.0 as int, *plan),
        homes.fits(*d),
        old(sides).inv() && old(sides).live(),
        graphs_owned(*old(graphs), old(sides).devices()),
        gpus_are(gpus@, old(sides).devices()),
    ensures
        capture_step_holds(
            (*old(sides), *final(sides)),
            (*old(graphs), *final(graphs)),
            !(r is Err && r->Err_0 is Graph),
        ),
        d.plans@[of.0 as int].captured is None ==> no_graph(
            (*old(sides), *final(sides)),
            (*old(graphs), *final(graphs)),
        ),
        r matches Ok(x) ==> plan_captured(
            *d,
            of.0 as int,
            final(sides).devices(),
            *final(graphs),
            x,
            own_of(*plan),
        ),
        r matches Ok(x) ==> of.1 ==> !x.loose && x.slices@.len() > 0,
        r matches Ok(x) ==> d.plans@[of.0 as int].captured is Some && !no_collective(
            *d,
            of.0 as int,
        ) ==> x.slices@.len() > 0,
{
    let (q, graph_asked, overlap) = of;
    proof {
        lemma_only_same(*sides, *graphs);
        reveal(no_graph);
        reveal(plan_captured);
        reveal(eager_unsliced);
    }
    let eager = d.plans[q].captured.is_none();
    let any = any_launch(plan.events().events.as_slice());
    let slices_asked = graph_asked || !eager && first_collective(d, q).is_some();
    if slices_asked && (eager || !any) {
        return Err(PlansNotCaptured::LooseCollective { plan: q });
    }
    let loose = !graph_asked;
    if !any {
        return Ok(
            PlanRuns {
                events: copy_plan_events(plan.events()),
                launches: Vec::new(),
                places: Vec::new(),
                slices: Vec::new(),
                loose,
            },
        );
    }
    let events = grouped(d, q, plan);
    let launches = match keep_launches(d, q, &events) {
        Ok(kept) => kept,
        Err(event) => return Err(PlansNotCaptured::Launch { plan: q, event }),
    };
    let launched = match launches_of(d, q, events.events.as_slice()) {
        Ok(ls) => ls,
        Err(event) => return Err(PlansNotCaptured::Launch { plan: q, event }),
    };
    let frame = match homes.frame(d, q, top_ints(&d.plans[q].frame).as_slice()) {
        Ok(x) => x,
        Err(why) => return Err(PlansNotCaptured::Frame { plan: q, why }),
    };
    proof {
        reveal(bases_in_order);
    }
    let mut x = PlanRuns {
        events,
        launches,
        places: on_gpus(d, frame.bases.as_slice()),
        slices: Vec::new(),
        loose,
    };
    if eager {
        return match check_eager_launches(
            sides,
            gpus,
            (&x, launched.as_slice(), &frame),
            Ghost(*graphs),
        ) {
            Ok(()) => Ok(x),
            Err((event, fault)) => Err(PlansNotCaptured::Refused { plan: q, event, fault }),
        };
    }
    let ghost x0 = x;
    let at = match capture_plan(
        (d, q, overlap),
        sides,
        gpus,
        (&x, launched.as_slice(), &frame),
        graphs,
    ) {
        Ok(at) => at,
        Err(NotCaptured::Refused(event, fault)) => return Err(
            PlansNotCaptured::Refused { plan: q, event, fault },
        ),
        Err(NotCaptured::Graph(fault)) => return Err(PlansNotCaptured::Graph(fault)),
        Err(NotCaptured::Order(first, event)) => return Err(
            PlansNotCaptured::Order { plan: q, first, event },
        ),
    };
    if slices_asked && at.is_empty() {
        return Err(PlansNotCaptured::LooseCollective { plan: q });
    }
    x.slices = at;
    proof {
        if x.slices@.len() > 0 {
            assert forall|n: int| 0 <= n < x.slices@.len() implies slice_made(
                *d,
                q as int,
                sides.devices(),
                *graphs,
                x,
                #[trigger] x.slices@[n],
            ) by {
                reveal(slices_made);
                assert(slice_made(*d, q as int, sides.devices(), *graphs, x0, x.slices@[n]));
                reveal(slice_made);
            }
        }
    }
    Ok(x)
}

// ---------------------------------------------------------------- Every plan
/// **The graphs of every plan that is to be captured, made once at startup, on every GPU.** Each
/// captured graph is put on `graphs` at once, on its GPU's row. So after Ok and after every Err the
/// list has all live graphs of every handle, and the teardown destroys them. Only a failed capture
/// ends the sides. Nothing is submitted. `depth`: how many submissions may be in flight. If more
/// than one, each plan with a collective must get its graphs (`collectives_captured`).
/// `side_by_side_tokens`: launches may run at one time in the graphs of the plans whose records
/// have at most so many batch tokens.
pub(super) fn capture_plans<B: Backend, K: HostKernel<B>>(
    d: &DeploymentData,
    (depth, side_by_side_tokens): (usize, u64),
    opened: &OpenedPlans<K::Unit>,
    homes: &SessionAllocations,
    sides: &mut Sides<B>,
    graphs: &mut NestedLists<RunGraph<B>>,
) -> (r: Result<Vec<PlanRuns>, PlansNotCaptured>)
    requires
        input_bounds_ok(*d) && all_plan_events_match(*d, *opened),
        homes.fits(*d),
        old(sides).inv() && old(sides).live(),
        graphs_owned(*old(graphs), old(sides).devices()) && captures_live(old(sides).devices()),
    ensures
        final(sides).inv() && final(sides).live() == !(r is Err && r->Err_0 is Graph),
        graphs_owned(*final(graphs), final(sides).devices()),
        only_graphs((*old(sides), *final(sides)), (*old(graphs), *final(graphs))),
        r matches Ok(runs) ==> graphs_right::<B, K>(
            *d,
            final(sides).devices(),
            *final(graphs),
            runs@,
            *opened,
        ),
        r matches Ok(runs) ==> collectives_captured(*d, depth as nat, runs@),
{
    let ghost (s0, g0) = (*sides, *graphs);
    let gpus = sides.device_ids();
    let mut out: Vec<PlanRuns> = Vec::with_capacity(d.plans.len());
    let mut q: usize = 0;
    proof {
        lemma_only_same(s0, g0);
        reveal(gpus_are);
        reveal(all_plan_events_match);
    }
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            out@.len() == q,
            input_bounds_ok(*d) && all_plan_events_match(*d, *opened),
            opened.spec_plans().len() == d.plans@.len(),
            depth > 1 ==> forall|p: int|
                0 <= p < q ==> no_collective(*d, p) || !(#[trigger] out@[p]).loose
                    && out@[p].slices@.len() > 0,
            homes.fits(*d),
            s0 == *old(sides) && g0 == *old(graphs),
            capture_step_holds((s0, *sides), (g0, *graphs), true),
            gpus_are(gpus@, sides.devices()),
            forall|p: int|
                0 <= p < q ==> plan_captured(
                    *d,
                    p,
                    sides.devices(),
                    *graphs,
                    #[trigger] out@[p],
                    own_of(opened.spec_plans()[p]),
                ),
        decreases d.plans@.len() - q,
    {
        let ghost (s1, g1) = (*sides, *graphs);
        proof {
            reveal(all_plan_events_match);
        }
        let graph_asked = depth > 1 && first_collective(d, q).is_some();
        let r = capture_one(
            d,
            (q, graph_asked, may_overlap(d, q, opened.plan(q).params(), side_by_side_tokens)),
            opened.plan(q),
            homes,
            gpus.as_slice(),
            sides,
            graphs,
        );
        proof {
            lemma_only_more((s1, *sides), (g1, *graphs));
            lemma_only_twice((s0, s1, *sides), (g0, g1, *graphs));
            assert(gpus_are(gpus@, sides.devices())) by {
                reveal(gpus_are);
            }
            assert forall|p: int| 0 <= p < q implies plan_captured(
                *d,
                p,
                sides.devices(),
                *graphs,
                #[trigger] out@[p],
                own_of(opened.spec_plans()[p]),
            ) by {
                lemma_plan_made_kept(
                    *d,
                    p,
                    (s1.devices(), sides.devices()),
                    (g1, *graphs),
                    out@[p],
                    own_of(opened.spec_plans()[p]),
                );
            }
        }
        out.push(r?);
        q += 1;
    }
    proof {
        sides.lemma_owners_apart();
        assert(captures_live(sides.devices())) by {
            reveal(only_graphs);
            lemma_captures_live(s0.devices(), sides.devices());
        }
        lemma_graphs_made::<B, K>(*d, sides.devices(), *graphs, out@, *opened);
        reveal(collectives_captured);
    }
    Ok(out)
}

// ---------------------------------------------------------------- What it refuses
/// A graph that one GPU's handle captured is refused on another GPU's row: the row would not be
/// that handle's live graphs.
proof fn lemma_other_row_refused<B: Backend>(
    graphs: NestedLists<RunGraph<B>>,
    devs: Seq<B>,
    d: int,
    i: int,
)
    requires
        0 <= d < devs.len() && 0 <= i < graphs@[d].len(),
        B::graph_on(&graphs@[d][i].graph()).1 != devs[d].view().device,
    ensures
        !graphs_owned(graphs, devs),
{
    reveal(graphs_owned);
    reveal(graphs_listed);
    if graphs_owned(graphs, devs) {
        assert(graphs_listed(graphs@[d], devs[d].view()));
    }
}

} // verus!
