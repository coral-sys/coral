//! **The runs of a plan's launches that are captured when it is opened.** A run is an unbroken
//! slice `lo..hi` of the plan's list, all launches of one GPU. A record submits it whole, as one
//! replay (`Sides::replay`).
//!
//! What ends a run: ANY event that does not join it, on whatever owner (`runs_on`). So:
//! - no entry of a log holds an event the record has not come to: the step goes from `lo` to `hi`,
//!   or stays at `lo`;
//! - no host unit lies inside, so one set of evidence serves every event of the run;
//! - a launch that is not packed once (it reads a parameter) is in no run, and the record packs it
//!   itself.
//!
//! On two GPUs the plan's list has the GPUs' launches in turns; the runs are those of the list with
//! each GPU's launches together (`plan_events::grouped::by_gpu`).
#[cfg(verus_keep_ghost)]
use crate::runner::graph::{lemma_launches_on_all, run_shaped, RunEvent};
use crate::runner::packed::PackedLaunches;
use crate::runner::run_order::first_lost;
#[cfg(verus_keep_ghost)]
use crate::runner::run_order::keeps_needs;
#[cfg(verus_keep_ghost)]
use crate::runner::packed::{launch_denotations, bases_included};
use crate::runner::plan_events::{Doing as PlanDoing, PlanEvent, PlanOwner};
#[cfg(verus_keep_ghost)]
use crate::runner::record::{run_of_record, Doing, EventWork, LogOwner};
use crate::runner::sides::replay::RunGraph;
#[cfg(verus_keep_ghost)]
use crate::runner::sides::run_log;
#[cfg(verus_keep_ghost)]
use crate::runner::sides::teardown::{graphs_listed, graphs_owned};
use crate::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use coral_collections::nested_lists::NestedLists;
use coral_collections::ragged::RaggedRef;
use coral_plan_ir::data::LaunchData;
use coral_runtime_plugin::plugin::backend::{Backend, Fault};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{
    frame_args, packs, same_handle, HandleView, InvocationFrame,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{DeviceId, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::launches_on;
use vstd::prelude::*;

verus! {

/// Event `e` is a launch on GPU `x`.
pub closed spec fn launch_on(e: PlanEvent, x: u64) -> bool {
    e.owner == PlanOwner::Device(x) && e.doing is Launch
}

/// **`lo..hi` is a run of GPU `x`'s launches in the plan's list `pe`**: not empty, and every event
/// of it a launch on `x`.
#[verifier::opaque]
pub open spec fn plan_run(pe: Seq<PlanEvent>, x: u64, lo: int, hi: int) -> bool {
    &&& 0 <= lo < hi <= pe.len()
    &&& forall|e: int| lo <= e < hi ==> launch_on(#[trigger] pe[e], x)
}

/// What `plan_run` says, for readers outside this module.
pub proof fn lemma_plan_run(pe: Seq<PlanEvent>, x: u64, lo: int, hi: int)
    requires
        plan_run(pe, x, lo, hi),
    ensures
        0 <= lo < hi <= pe.len(),
        forall|e: int|
            lo <= e < hi ==> (#[trigger] pe[e]).owner == PlanOwner::Device(x)
                && pe[e].doing is Launch,
{
    reveal(plan_run);
    assert forall|e: int| lo <= e < hi implies (#[trigger] pe[e]).owner == PlanOwner::Device(x)
        && pe[e].doing is Launch by {
        assert(launch_on(pe[e], x));
    }
}

/// One run: the events `lo..hi` of the plan's list.
pub struct PlanRun {
    /// The first event.
    pub lo: usize,
    /// The end: the event after the last.
    pub hi: usize,
}

/// `r` is a run of GPU `x`'s launches, each packed once.
#[verifier::opaque]
pub closed spec fn run_packed(pe: Seq<PlanEvent>, x: u64, packed: Seq<bool>, r: PlanRun) -> bool {
    &&& plan_run(pe, x, r.lo as int, r.hi as int)
    &&& forall|e: int| r.lo <= e < r.hi ==> #[trigger] packed[e]
}

/// What `run_packed` says.
pub proof fn lemma_run_packed(pe: Seq<PlanEvent>, x: u64, packed: Seq<bool>, r: PlanRun)
    ensures
        run_packed(pe, x, packed, r) <==> plan_run(pe, x, r.lo as int, r.hi as int) && forall|
            e: int,
        |
            r.lo <= e < r.hi ==> #[trigger] packed[e],
{
    reveal(run_packed);
}

/// The events `lo..i` are launches on `x`, each packed once: the run still open before event `i`.
#[verifier::opaque]
spec fn open_run(pe: Seq<PlanEvent>, x: u64, packed: Seq<bool>, lo: int, i: int) -> bool {
    &&& 0 <= lo <= i <= pe.len()
    &&& forall|e: int|
        #![trigger pe[e]]
        #![trigger packed[e]]
        lo <= e < i ==> launch_on(pe[e], x) && packed[e]
}

/// An open run that is not empty is a run whose launches are each packed once (`run_packed`).
proof fn lemma_run_closes(pe: Seq<PlanEvent>, x: u64, packed: Seq<bool>, r: PlanRun)
    requires
        open_run(pe, x, packed, r.lo as int, r.hi as int),
        r.lo < r.hi,
    ensures
        run_packed(pe, x, packed, r),
{
    reveal(open_run);
    reveal(plan_run);
    reveal(run_packed);
}

/// The longest runs of GPU `x`'s launches in `pe`, in order. `packed[i]`: event `i`'s launches are
/// packed once; a launch that is not ends the run before it and is in none.
pub fn runs_on(pe: &[PlanEvent], x: u64, packed: &[bool]) -> (r: Vec<PlanRun>)
    requires
        packed@.len() == pe@.len(),
    ensures
        forall|k: int| 0 <= k < r@.len() ==> run_packed(pe@, x, packed@, #[trigger] r@[k]),
{
    let mut out: Vec<PlanRun> = Vec::new();
    let mut lo: usize = 0;
    let mut i: usize = 0;
    proof {
        reveal(open_run);
    }
    while i < pe.len()
        invariant
            lo <= i <= pe@.len(),
            packed@.len() == pe@.len(),
            open_run(pe@, x, packed@, lo as int, i as int),
            forall|k: int| 0 <= k < out@.len() ==> run_packed(pe@, x, packed@, #[trigger] out@[k]),
        decreases pe@.len() - i,
    {
        let here = match pe[i].owner {
            PlanOwner::Device(y) => y == x,
            PlanOwner::Host(_) => false,
        };
        let joins = here && matches!(pe[i].doing, PlanDoing::Launch { .. }) && packed[i];
        if !joins {
            if lo < i {
                let run = PlanRun { lo, hi: i };
                proof {
                    lemma_run_closes(pe@, x, packed@, run);
                }
                out.push(run);
            }
            lo = i + 1;
        }
        proof {
            reveal(open_run);
        }
        i += 1;
    }
    if lo < i {
        let run = PlanRun { lo, hi: i };
        proof {
            lemma_run_closes(pe@, x, packed@, run);
        }
        out.push(run);
    }
    out
}

/// Whether GPU `x` has no event in `pe` from `hi` on: a run that ends there is the last on its
/// owner, so its replay gives the GPU's ticket.
pub fn owner_ends(pe: &[PlanEvent], x: u64, hi: usize) -> (r: bool)
    requires
        hi <= pe@.len(),
    ensures
        r == forall|i: int|
            hi <= i < pe@.len() ==> (#[trigger] pe@[i]).owner != PlanOwner::Device(x),
{
    let mut i: usize = hi;
    while i < pe.len()
        invariant
            hi <= i <= pe@.len(),
            forall|j: int| hi <= j < i ==> (#[trigger] pe@[j]).owner != PlanOwner::Device(x),
        decreases pe@.len() - i,
    {
        let here = match pe[i].owner {
            PlanOwner::Device(y) => y == x,
            PlanOwner::Host(_) => false,
        };
        if here {
            assert(pe@[i as int].owner == PlanOwner::Device(x));
            return false;
        }
        i += 1;
    }
    true
}

/// Whether some launch of `ls` is on GPU `x`.
fn any_on(ls: &[LaunchData], x: u64) -> (r: bool)
    ensures
        r ==> launches_on(launch_denotations(ls@), DeviceId(x as nat)).len() > 0,
{
    let mut i: usize = 0;
    while i < ls.len()
        invariant
            i <= ls@.len(),
        decreases ls@.len() - i,
    {
        if ls[i].device == x {
            proof {
                lemma_launches_on_all(launch_denotations(ls@), DeviceId(x as nat));
                assert(launch_denotations(ls@)[i as int] == ls@[i as int].den());
                reveal(LaunchData::den);
                assert(launch_denotations(ls@)[i as int].device == DeviceId(x as nat));
                assert(launches_on(launch_denotations(ls@), DeviceId(x as nat)).contains(i as int));
            }
            return true;
        }
        i += 1;
    }
    false
}

/// The run's events as the graph takes them: event `lo + q`'s launches on the table's device, and
/// the calls packed for them.
pub closed spec fn run_events<B: Backend>(
    t: PackedLaunches<B>,
    lo: int,
    n: nat,
    calls: spec_fn(int) -> Seq<coral_spec::execution::run::Sent>,
) -> Seq<RunEvent> {
    Seq::new(
        n,
        |q: int|
            RunEvent {
                ix: launches_on(launch_denotations(t.launches(lo + q)), t.device()),
                calls: calls(q),
            },
    )
}

/// A captured run of a plan: the events `lo..hi` of its list and their graph.
pub struct CapturedRun<B: Backend> {
    /// The first event.
    pub lo: usize,
    /// The end: the event after the last.
    pub hi: usize,
    /// Its graph.
    pub graph: RunGraph<B>,
    /// The first pair of its events, by their places in the run, whose order the graph lost: the
    /// one that has to come first, and the one that needs it. None when the graph keeps every need.
    pub lost: Option<(usize, usize)>,
}

/// The graph's run is the events of table `t` from `lo` on: each one's launches on the device, with
/// calls right at every record that has the table's buffers where the table has them.
#[verifier::opaque]
pub open spec fn captured_from<B: Backend>(
    t: PackedLaunches<B>,
    lo: int,
    run: Seq<RunEvent>,
) -> bool {
    &&& run_shaped(run)
    &&& forall|q: int|
        0 <= q < run.len() ==> (#[trigger] run[q]).ix == launches_on(
            launch_denotations(t.launches(lo + q)),
            t.device(),
        ) && forall|f: InvocationFrame, m: Mem|
            bases_included(t.spec_bases(), f.bases@) ==> #[trigger] packs(
                launch_denotations(t.launches(lo + q)),
                t.device(),
                frame_args(f),
                m,
                run[q].calls,
            )
}

/// `v1` is the handle `v0` with more graphs captured, or as many: the same handle in all else, with
/// nothing submitted, and every graph it had. No graph ended, and each new one is live. It may have
/// failed.
#[verifier::opaque]
pub open spec fn only_captured(v0: HandleView, v1: HandleView) -> bool {
    &&& same_handle(v0, HandleView { captured: v0.captured, graph_comms: v0.graph_comms, ..v1 })
    &&& run_log(v1) == run_log(v0)
    &&& forall|id: nat| #[trigger]
        v0.captured.contains_key(id) ==> v1.captured.contains_key(id) && v1.captured[id]
            == v0.captured[id]
    &&& forall|id: nat| #[trigger]
        v0.graph_comms.contains_key(id) ==> v1.graph_comms.contains_key(id)
    &&& forall|id: nat| #[trigger]
        v1.captured.contains_key(id) ==> v0.captured.contains_key(id)
            || v1.graph_comms.contains_key(id)
}

/// `v1` has one live graph more than `v0`, graph `id`, whatever communicators it holds. With it a
/// close knows which graphs to end before it ends a communicator.
#[verifier::opaque]
pub open spec fn graphs_grew(v0: HandleView, v1: HandleView, id: nat) -> bool {
    !v0.captured.contains_key(id) && v1.graph_comms == v0.graph_comms.insert(id, v1.graph_comms[id])
}

/// Captures on device `d` alone, or on none.
#[verifier::opaque]
pub open spec fn captured_on<B: Backend>(s0: Sides<B>, s1: Sides<B>, d: int) -> bool {
    &&& s1.arena() == s0.arena() && s1.sid() == s0.sid() && s1.hosts() == s0.hosts()
        && s1.devices().len() == s0.devices().len()
    &&& forall|d2: int|
        0 <= d2 < s0.devices().len() && d2 != d ==> #[trigger] s1.devices()[d2] == s0.devices()[d2]
    &&& only_captured(s0.devices()[d].view(), s1.devices()[d].view())
}

/// **A capture on device `d` that gave `new` loses no live graph**. A list that named every live
/// graph of a handle before the capture (`graphs_listed`) still does after it: on device `d` with
/// `new` pushed, on every other device unchanged. `new` is `None` when nothing was captured and
/// when the capture failed.
#[verifier::opaque]
pub open spec fn lists_kept<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    d: int,
    new: Option<RunGraph<B>>,
) -> bool {
    forall|d2: int, gs: Seq<RunGraph<B>>|
        0 <= d2 < s0.devices().len() && #[trigger] graphs_listed(gs, s0.devices()[d2].view())
            ==> graphs_listed(
            if d2 == d && new is Some {
                gs.push(new->0)
            } else {
                gs
            },
            s1.devices()[d2].view(),
        )
}

/// What a capture says of the handles keeps the lists.
proof fn lemma_lists_kept<B: Backend>(s0: Sides<B>, s1: Sides<B>, d: int, new: Option<RunGraph<B>>)
    requires
        0 <= d < s0.devices().len(),
        captured_on(s0, s1, d),
        new matches Some(g) ==> g.of(s1.devices()[d].view()) && graphs_grew(
            s0.devices()[d].view(),
            s1.devices()[d].view(),
            B::graph_id(&g.graph()),
        ),
        new is None ==> s1.devices()[d].view().graph_comms == s0.devices()[d].view().graph_comms,
    ensures
        lists_kept(s0, s1, d, new),
{
    reveal(lists_kept);
    reveal(captured_on);
    let (v0, v1) = (s0.devices()[d].view(), s1.devices()[d].view());
    assert forall|gs: Seq<RunGraph<B>>| #[trigger] graphs_listed(gs, v0) implies graphs_listed(
        if new is Some {
            gs.push(new->0)
        } else {
            gs
        },
        v1,
    ) by {
        reveal(graphs_listed);
        reveal(only_captured);
        reveal(same_handle);
        reveal(graphs_grew);
        let after = if new is Some {
            gs.push(new->0)
        } else {
            gs
        };
        if let Some(g) = new {
            g.lemma_of(v1);
        }
        assert forall|i: int| 0 <= i < after.len() implies B::graph_on(
            &(#[trigger] after[i]).graph(),
        ) == (v1.sid, v1.device, v1.number) && v1.captured.contains_key(
            B::graph_id(&after[i].graph()),
        ) && v1.graph_comms.contains_key(B::graph_id(&after[i].graph())) by {
            if i < gs.len() {
                assert(after[i] == gs[i] && v0.captured.contains_key(B::graph_id(&gs[i].graph())));
            }
        }
        // Each graph on the old list was captured before, and the new one was not, so the ids
        // differ.
        assert forall|i: int, j: int| 0 <= i < j < after.len() implies B::graph_id(
            &(#[trigger] after[i]).graph(),
        ) != B::graph_id(&(#[trigger] after[j]).graph()) by {
            assert(after[i] == gs[i] && v0.captured.contains_key(B::graph_id(&gs[i].graph())));
            if j < gs.len() {
                assert(after[j] == gs[j]);
            }
        }
        assert forall|id: nat| #[trigger] v1.graph_comms.contains_key(id) implies exists|i: int|
            0 <= i < after.len() && B::graph_id(&(#[trigger] after[i]).graph()) == id by {
            if v0.graph_comms.contains_key(id) {
                let i = choose|i: int|
                    0 <= i < gs.len() && B::graph_id(&(#[trigger] gs[i]).graph()) == id;
                assert(after[i] == gs[i]);
            } else {
                assert(after[gs.len() as int] == new->0);
            }
        }
    }
}

/// **The session's graphs over a capture**: `gs1` is `gs0` with `new` pushed onto list `d`, or
/// `gs0` when the capture gave none, so the lists still are the live graphs of every handle, as the
/// teardown asks.
pub proof fn lemma_owned_after_capture<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    d: int,
    new: Option<RunGraph<B>>,
    gs0: NestedLists<RunGraph<B>>,
    gs1: NestedLists<RunGraph<B>>,
)
    requires
        0 <= d < s0.devices().len(),
        s1.devices().len() == s0.devices().len(),
        lists_kept(s0, s1, d, new),
        graphs_owned(gs0, s0.devices()),
        new matches Some(g) ==> gs1@ == gs0@.update(d, gs0@[d].push(g)),
        new is None ==> gs1@ == gs0@,
    ensures
        graphs_owned(gs1, s1.devices()),
{
    reveal(graphs_owned);
    reveal(lists_kept);
    assert forall|d2: int| 0 <= d2 < s1.devices().len() implies graphs_listed(
        #[trigger] gs1@[d2],
        s1.devices()[d2].view(),
    ) by {
        assert(graphs_listed(gs0@[d2], s0.devices()[d2].view()));
    }
}

/// A capture that fails after the graph was made, and gives no graph back while the handle still
/// has it, loses it: the caller's list no longer names every live graph, and the teardown could
/// never end the communicators it uses.
proof fn lemma_dropped_graph_is_lost<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    d: int,
    id: nat,
    gs: Seq<RunGraph<B>>,
)
    requires
        0 <= d < s0.devices().len(),
        graphs_grew(s0.devices()[d].view(), s1.devices()[d].view(), id),
        graphs_listed(gs, s0.devices()[d].view()),
    ensures
        !lists_kept(s0, s1, d, None),
{
    let (v0, v1) = (s0.devices()[d].view(), s1.devices()[d].view());
    reveal(graphs_grew);
    assert(v1.graph_comms.contains_key(id));
    assert(!graphs_listed(gs, v1)) by {
        reveal(graphs_listed);
        assert forall|i: int| 0 <= i < gs.len() implies B::graph_id(&(#[trigger] gs[i]).graph())
            != id by {
            assert(v0.captured.contains_key(B::graph_id(&gs[i].graph())));
        }
    }
    reveal(lists_kept);
}

/// A capture is refused if it leaves behind a graph that the handle knows as captured but not as
/// live: a list of the live graphs would not have it.
proof fn lemma_dead_capture_refused(v0: HandleView, v1: HandleView, id: nat)
    requires
        !v0.captured.contains_key(id) && v1.captured.contains_key(id)
            && !v1.graph_comms.contains_key(id),
    ensures
        !only_captured(v0, v1),
{
    reveal(only_captured);
}

/// A call that captured nothing.
proof fn lemma_captured_none<B: Backend>(s: Sides<B>, d: int)
    ensures
        captured_on(s, s, d),
{
    reveal(captured_on);
    reveal(only_captured);
    reveal(same_handle);
}

/// Capture run `run` of the table's device, device `d` of the sides, as one graph. `needs` lists,
/// for each event of the run, the earlier ones that it must come behind (`run_order::run_needs`).
/// The backend chooses the graph's order, and `lost` of the answer names the first need that the
/// order does not keep. Such a graph is captured all the same: the caller keeps it, to end it at
/// teardown, and must not serve from it.
///
/// `Ok(None)`: an event of the run is not packed, or has no launch on the device; nothing was
/// captured, and the record launches it. Runs captured before one that is refused stay captured,
/// and their graphs stay with the caller, who ends them at teardown.
pub fn capture_run<'p, B: Backend>(
    sides: &mut Sides<B>,
    d: usize,
    t: &PackedLaunches<'p, B>,
    x: u64,
    run: PlanRun,
    needs: RaggedRef<'_, usize>,
) -> (r: Result<Option<CapturedRun<B>>, Fault>)
    requires
        old(sides).inv(),
        d < old(sides).devices().len(),
        old(sides).live(),
        t.spec_packing_handle() == (
            old(sides).devices()[d as int].view().sid,
            old(sides).devices()[d as int].view().device,
            old(sides).devices()[d as int].view().number,
        ),
        t.device() == DeviceId(x as nat),
        run.lo < run.hi <= t.len(),
        needs@.len() == run.hi - run.lo,
    ensures
        final(sides).inv(),
        final(sides).arena() == old(sides).arena() && final(sides).sid() == old(sides).sid()
            && final(sides).hosts() == old(sides).hosts() && final(sides).devices().len() == old(
            sides,
        ).devices().len(),
        captured_on(*old(sides), *final(sides), d as int),
        r matches Ok(None) ==> *final(sides) == *old(sides),
        final(sides).live() == (r is Ok),
        r matches Ok(Some(c)) ==> c.lo == run.lo && c.hi == run.hi && c.graph.of(
            final(sides).devices()[d as int].view(),
        ) && captured_from(*t, run.lo as int, c.graph.run()) && c.graph.run().len() == run.hi
            - run.lo && (c.lost is None ==> keeps_needs(needs, c.graph.before())) && graphs_grew(
            old(sides).devices()[d as int].view(),
            final(sides).devices()[d as int].view(),
            B::graph_id(&c.graph.graph()),
        ),
        r is Err ==> final(sides).devices()[d as int].view().graph_comms == old(
            sides,
        ).devices()[d as int].view().graph_comms,
        lists_kept(
            *old(sides),
            *final(sides),
            d as int,
            match r {
                Ok(Some(c)) => Some(c.graph),
                _ => None,
            },
        ),
{
    let ghost s0 = *sides;
    proof {
        lemma_captured_none(*sides, d as int);
        lemma_lists_kept(*sides, *sides, d as int, None);
    }
    let mut ops: Vec<&B::Packed> = Vec::new();
    let ghost dev = t.device();
    let mut i: usize = run.lo;
    while i < run.hi
        invariant
            run.lo <= i <= run.hi <= t.len(),
            ops@.len() == i - run.lo,
            *sides == *old(sides),
            captured_on(*old(sides), *old(sides), d as int) && old(sides).live(),
            lists_kept(*old(sides), *old(sides), d as int, None),
            sides.inv(),
            dev == t.device(),
            dev == DeviceId(x as nat),
            forall|k: int| 0 <= k < i - run.lo ==> op_right(*t, run.lo + k, *#[trigger] ops@[k]),
        decreases run.hi - i,
    {
        if !any_on(t.read_launches(i), x) {
            return Ok(None);
        }
        match t.packed(i) {
            Some(p) => {
                proof {
                    reveal(op_right);
                }
                ops.push(p);
            },
            None => return Ok(None),
        }
        i += 1;
    }
    let ghost events = run_events(*t, run.lo as int, ops@.len(), |q: int| B::packed(ops@[q]));
    proof {
        lemma_captured_from(*t, run.lo as int, ops@, events);
        assert forall|i: int| 0 <= i < ops@.len() implies #[trigger] B::packed_on(ops@[i])
            == t.spec_packing_handle() by {
            reveal(op_right);
            assert(op_right(*t, run.lo + i, *ops@[i]));
        }
    }
    proof {
        reveal(captured_on);
        reveal(only_captured);
        reveal(graphs_grew);
    }
    match sides.capture(d, ops.as_slice(), needs, Ghost(events)) {
        Ok((graph, order)) => {
            proof {
                lemma_lists_kept(s0, *sides, d as int, Some(graph));
            }
            let lost = first_lost(needs, &order);
            Ok(Some(CapturedRun { lo: run.lo, hi: run.hi, graph, lost }))
        },
        Err(f) => {
            proof {
                lemma_lists_kept(s0, *sides, d as int, None);
            }
            Err(f)
        },
    }
}

/// Op `p` is what the table packed for event `i`, which has a launch on the device.
#[verifier::opaque]
spec fn op_right<B: Backend>(t: PackedLaunches<B>, i: int, p: B::Packed) -> bool {
    let ls = launch_denotations(t.launches(i));
    &&& B::packed_on(&p) == t.spec_packing_handle()
    &&& B::packed(&p).len() == launches_on(ls, t.device()).len() && launches_on(
        ls,
        t.device(),
    ).len() > 0
    &&& forall|f: InvocationFrame, m: Mem|
        bases_included(t.spec_bases(), f.bases@) ==> #[trigger] packs(
            ls,
            t.device(),
            frame_args(f),
            m,
            B::packed(&p),
        )
}

/// The ops found give the graph's run.
proof fn lemma_captured_from<B: Backend>(
    t: PackedLaunches<B>,
    lo: int,
    ops: Seq<&B::Packed>,
    events: Seq<RunEvent>,
)
    requires
        ops.len() > 0,
        events == run_events(t, lo, ops.len(), |q: int| B::packed(ops[q])),
        forall|k: int| 0 <= k < ops.len() ==> op_right(t, lo + k, *#[trigger] ops[k]),
    ensures
        captured_from(t, lo, events),
        run_shaped(events),
        events.len() == ops.len(),
        forall|q: int| 0 <= q < ops.len() ==> (#[trigger] events[q]).calls == B::packed(ops[q]),
{
    reveal(captured_from);
    reveal(op_right);
    reveal(run_shaped);
    assert forall|q: int, l: int| 0 <= q < events.len() && 0 <= l < events[q].ix.len() implies 0
        <= #[trigger] events[q].ix[l] by {
        lemma_launches_on_all(launch_denotations(t.launches(lo + q)), t.device());
    }
    assert forall|q: int| 0 <= q < events.len() implies (#[trigger] events[q]).ix.len() > 0
        && events[q].calls.len() == events[q].ix.len() by {
        assert(op_right(t, lo + q, *ops[q]));
    }
    assert forall|q: int| 0 <= q < events.len() implies (#[trigger] events[q]).ix == launches_on(
        launch_denotations(t.launches(lo + q)),
        t.device(),
    ) && forall|f: InvocationFrame, m: Mem|
        bases_included(t.spec_bases(), f.bases@) ==> #[trigger] packs(
            launch_denotations(t.launches(lo + q)),
            t.device(),
            frame_args(f),
            m,
            events[q].calls,
        ) by {
        assert(op_right(t, lo + q, *ops[q]));
    }
}

/// The record's items are the plan's events, one for one: a launch of GPU `x` carries the table's
/// launches on owner `owner`; no other item is on that owner unless its event is on `x`.
#[verifier::opaque]
pub open spec fn items_of<B: Backend>(
    pe: Seq<PlanEvent>,
    x: u64,
    t: PackedLaunches<B>,
    ws: Seq<EventWork>,
    owner: LogOwner,
) -> bool {
    &&& ws.len() == pe.len() && owner is Device
    &&& forall|i: int|
        0 <= i < ws.len() ==> ((#[trigger] ws[i]).owner == owner <==> pe[i].owner
            == PlanOwner::Device(x))
    &&& forall|i: int|
        0 <= i < ws.len() && launch_on(pe[i], x) ==> ((#[trigger] ws[i]).work matches Doing::Launch(
            ls,
        ) && ls@ == t.launches(i))
}

/// What `owner_ends` found in the plan's list holds for the list of every record: whether `owner`
/// has an event from `hi` on.
pub proof fn lemma_owner_ends<B: Backend>(
    pe: (Seq<PlanEvent>, u64),
    t: PackedLaunches<B>,
    ws: Seq<EventWork>,
    owner: LogOwner,
    hi: int,
)
    requires
        items_of(pe.0, pe.1, t, ws, owner),
        0 <= hi,
    ensures
        (forall|i: int| hi <= i < ws.len() ==> (#[trigger] ws[i]).owner != owner) == (forall|i: int|

            hi <= i < pe.0.len() ==> (#[trigger] pe.0[i]).owner != PlanOwner::Device(pe.1)),
{
    reveal(items_of);
    if forall|i: int| hi <= i < ws.len() ==> (#[trigger] ws[i]).owner != owner {
        assert forall|i: int| hi <= i < pe.0.len() implies (#[trigger] pe.0[i]).owner
            != PlanOwner::Device(pe.1) by {
            assert(ws[i].owner != owner);
        }
    }
}

/// **A captured run is a run of every record that has the table's buffers where the table has
/// them** (`same_places` tests it); the record's own slots may be anywhere.
pub proof fn lemma_run_of_record<B: Backend>(
    pe: (Seq<PlanEvent>, u64),
    t: PackedLaunches<B>,
    lo: int,
    run: Seq<RunEvent>,
    rec: (nat, InvocationFrame, Seq<EventWork>),
    owner: LogOwner,
)
    requires
        plan_run(pe.0, pe.1, lo, lo + run.len()),
        captured_from(t, lo, run),
        items_of(pe.0, pe.1, t, rec.2, owner),
        bases_included(t.spec_bases(), rec.1.bases@),
    ensures
        run_of_record(rec, lo, run, t.device()),
{
    reveal(plan_run);
    reveal(captured_from);
    reveal(items_of);
    reveal(run_of_record);
    assert forall|q: int| 0 <= q < run.len() implies {
        let w = rec.2[lo + q];
        &&& w.owner == rec.2[lo].owner && w.owner is Device
        &&& w.work matches Doing::Launch(ls) && {
            let lds = ls@.map_values(|l: LaunchData| l.den());
            (#[trigger] run[q]).ix == launches_on(lds, t.device()) && forall|m: Mem| #[trigger]
                packs(lds, t.device(), frame_args(rec.1), m, run[q].calls)
        }
    } by {
        assert(launch_on(pe.0[lo + q], pe.1) && launch_on(pe.0[lo], pe.1));
        let w = rec.2[lo + q];
        assert(w.owner == owner && rec.2[lo].owner == owner);
        let ls = w.work->Launch_0;
        assert(ls@.map_values(|l: LaunchData| l.den()) =~= launch_denotations(t.launches(lo + q)));
    }
}

} // verus!
