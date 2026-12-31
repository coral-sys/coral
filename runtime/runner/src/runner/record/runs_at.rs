//! Which events of one record go to a device as one graph replay: the slices of its event list, the
//! graph of each, and when they fit the record.
//!
//! A slice is a stretch of consecutive launch events on one device ([`RunAt`]); a captured graph
//! holds the same launches (`RunGraph`). `runs_fit` says that every slice is one its graph replays.
//! It asks nothing of a launch in no slice: that one is launched by itself. `slices_cover` says
//! that no launch is left out; the engine asks it of a plan whose records may not go launch by
//! launch.
use crate::runner::sides::replay::RunGraph;
use super::*;
use coral_collections::nested_lists::NestedLists;

verus! {

/// Events `lo..hi` of one record, all launches on device `dev`, replayed by graph
/// `graphs[dev][graph]` of [`ReplaySlices`].
pub struct RunAt {
    /// The first event, by index into the record's events.
    pub lo: usize,
    /// Past the last event.
    pub hi: usize,
    /// The device, by index into the devices.
    pub dev: usize,
    /// The graph, by index into that device's graphs.
    pub graph: usize,
    /// No later event of the record is on this device's owner, so the replay gives the device's
    /// ticket.
    pub last: bool,
}

/// The slices of one record, in order, and every device's captured graphs. With no slice every
/// launch goes by itself.
pub struct ReplaySlices<'r, B: Backend> {
    /// The slices.
    pub at: &'r [RunAt],
    /// The captured graphs, one list for each device.
    pub graphs: &'r NestedLists<RunGraph<B>>,
}

/// The slices are in order and do not overlap, and every launch event of `ws` lies in one.
#[verifier::opaque]
pub open spec fn slices_cover(ws: Seq<EventWork>, at: Seq<RunAt>) -> bool {
    &&& forall|n: int| 0 <= n && n + 1 < at.len() ==> (#[trigger] at[n]).hi <= at[n + 1].lo
    &&& forall|i: int|
        0 <= i < ws.len() && (#[trigger] ws[i]).work is Launch ==> exists|n: int|
            0 <= n < at.len() && (#[trigger] at[n]).lo <= i < at[n].hi
}

/// Every slice of `x` fits record `rec` on the devices of `s`: its events are launches on its
/// device's owner, its graph is one that device's handle captured of the same launches with the
/// same calls and that keeps the plan's order of them, and `last` is right.
#[verifier::opaque]
pub open spec fn runs_fit<B: Backend>(
    s: Sides<B>,
    rec: (nat, InvocationFrame, Seq<EventWork>),
    x: ReplaySlices<B>,
) -> bool {
    forall|n: int|
        0 <= n < x.at@.len() ==> {
            let a = #[trigger] x.at@[n];
            let g = x.graphs@[a.dev as int][a.graph as int];
            &&& a.dev < s.devices().len() && a.dev < x.graphs@.len() && a.graph
                < x.graphs@[a.dev as int].len()
            &&& a.lo < a.hi <= rec.2.len() && g.run().len() == a.hi - a.lo
            &&& rec.2[a.lo as int].owner == LogOwner::Device(a.dev)
            &&& g.of(s.devices()[a.dev as int].view())
            &&& run_of_record(rec, a.lo as int, g.run(), s.devices()[a.dev as int].view().device)
            &&& keeps_after(rec.2, a.lo as int, g.run().len(), g.before())
            &&& a.last == last_on_owner(rec.2, a.hi - 1)
        }
}

/// `runs_fit` from facts another crate can state: `last` says that no event from `hi` on is on the
/// slice's owner.
pub proof fn lemma_runs_fit_from<B: Backend>(
    s: Sides<B>,
    rec: (nat, InvocationFrame, Seq<EventWork>),
    x: ReplaySlices<B>,
)
    requires
        forall|n: int|
            0 <= n < x.at@.len() ==> {
                let a = #[trigger] x.at@[n];
                let g = x.graphs@[a.dev as int][a.graph as int];
                &&& a.dev < s.devices().len() && a.dev < x.graphs@.len() && a.graph
                    < x.graphs@[a.dev as int].len()
                &&& a.lo < a.hi <= rec.2.len() && g.run().len() == a.hi - a.lo
                &&& rec.2[a.lo as int].owner == LogOwner::Device(a.dev)
                &&& g.of(s.devices()[a.dev as int].view())
                &&& run_of_record(
                    rec,
                    a.lo as int,
                    g.run(),
                    s.devices()[a.dev as int].view().device,
                )
                &&& keeps_after(rec.2, a.lo as int, g.run().len(), g.before())
                &&& a.last == forall|i: int|
                    a.hi <= i < rec.2.len() ==> (#[trigger] rec.2[i]).owner != LogOwner::Device(
                        a.dev,
                    )
            },
    ensures
        runs_fit(s, rec, x),
{
    assert forall|n: int| 0 <= n < x.at@.len() implies (#[trigger] x.at@[n]).last == last_on_owner(
        rec.2,
        x.at@[n].hi - 1,
    ) by {
        let a = x.at@[n];
        let run = x.graphs@[a.dev as int][a.graph as int].run();
        lemma_run_owner(rec, a.lo as int, run, s.devices()[a.dev as int].view().device, a.hi - 1);
    }
    reveal(runs_fit);
}

/// Every event of a run of a record is a launch on the run's first owner.
proof fn lemma_run_owner(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    first: int,
    run: Seq<RunEvent>,
    dev: DeviceId,
    i: int,
)
    requires
        run_of_record(rec, first, run, dev),
        first <= i < first + run.len(),
    ensures
        i < rec.2.len(),
        rec.2[i].owner == rec.2[first].owner,
        rec.2[i].work is Launch,
{
    reveal(run_of_record);
    assert(run[i - first].ix == run[i - first].ix);
    assert(rec.2[first + (i - first)] == rec.2[i]);
}

/// The slices still fit after any call that keeps the owners: it keeps every handle's identity and
/// captures.
pub proof fn lemma_runs_fit_kept<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    rec: (nat, InvocationFrame, Seq<EventWork>),
    x: ReplaySlices<B>,
)
    requires
        runs_fit(s0, rec, x),
        same_owners(s0, s1),
    ensures
        runs_fit(s1, rec, x),
{
    reveal(runs_fit);
    reveal(same_handle);
    assert forall|n: int| 0 <= n < x.at@.len() implies {
        let a = #[trigger] x.at@[n];
        let g = x.graphs@[a.dev as int][a.graph as int];
        &&& a.dev < s1.devices().len()
        &&& g.of(s1.devices()[a.dev as int].view())
        &&& s1.devices()[a.dev as int].view().device == s0.devices()[a.dev as int].view().device
    } by {
        let a = x.at@[n];
        let d = a.dev as int;
        assert(same_handle(s0.devices()[d].view(), s1.devices()[d].view()));
        x.graphs@[d][a.graph as int].lemma_kept(s0.devices()[d].view(), s1.devices()[d].view());
    }
}

/// Every event of a fitting slice is on its device's owner.
pub(super) proof fn lemma_slice_owner<B: Backend>(
    s: Sides<B>,
    rec: (nat, InvocationFrame, Seq<EventWork>),
    x: ReplaySlices<B>,
    n: int,
    i: int,
)
    requires
        runs_fit(s, rec, x),
        0 <= n < x.at@.len(),
        x.at@[n].lo <= i < x.at@[n].hi,
    ensures
        i < rec.2.len(),
        rec.2[i].owner == LogOwner::Device(x.at@[n].dev),
        rec.2[i].work is Launch,
{
    reveal(runs_fit);
    let a = x.at@[n];
    lemma_run_owner(
        rec,
        a.lo as int,
        x.graphs@[a.dev as int][a.graph as int].run(),
        s.devices()[a.dev as int].view().device,
        i,
    );
}

// Controls: what the two statements refuse.
/// `last` false on a slice that ends its owner does not fit.
proof fn lemma_last_missed<B: Backend>(
    s: Sides<B>,
    rec: (nat, InvocationFrame, Seq<EventWork>),
    x: ReplaySlices<B>,
    n: int,
)
    requires
        0 <= n < x.at@.len(),
        !x.at@[n].last,
        forall|i: int|
            x.at@[n].hi <= i < rec.2.len() ==> (#[trigger] rec.2[i]).owner != LogOwner::Device(
                x.at@[n].dev,
            ),
    ensures
        !runs_fit(s, rec, x),
{
    if runs_fit(s, rec, x) {
        reveal(runs_fit);
        lemma_slice_owner(s, rec, x, n, x.at@[n].hi - 1);
        assert(last_on_owner(rec.2, x.at@[n].hi - 1));
    }
}

/// `last` true on a slice with a later event `i` on its owner does not fit.
proof fn lemma_last_too_early<B: Backend>(
    s: Sides<B>,
    rec: (nat, InvocationFrame, Seq<EventWork>),
    x: ReplaySlices<B>,
    n: int,
    i: int,
)
    requires
        0 <= n < x.at@.len(),
        x.at@[n].last,
        x.at@[n].hi <= i < rec.2.len(),
        rec.2[i].owner == LogOwner::Device(x.at@[n].dev),
    ensures
        !runs_fit(s, rec, x),
{
    if runs_fit(s, rec, x) {
        reveal(runs_fit);
        lemma_slice_owner(s, rec, x, n, x.at@[n].hi - 1);
        assert(!last_on_owner(rec.2, x.at@[n].hi - 1));
    }
}

/// **A slice whose graph lost a wait of the plan does not fit**: the plan puts the slice's event
/// `b` behind its event `c`, and the graph does not.
proof fn lemma_wait_lost<B: Backend>(
    s: Sides<B>,
    rec: (nat, InvocationFrame, Seq<EventWork>),
    x: ReplaySlices<B>,
    n: int,
    c: int,
    b: int,
)
    requires
        0 <= n < x.at@.len(),
        0 <= c < b < x.at@[n].hi - x.at@[n].lo,
        rec.2[x.at@[n].lo + b].after@.contains(
            (rec.2[x.at@[n].lo + c].unit as nat, rec.2[x.at@[n].lo + c].local as nat),
        ),
        !x.graphs@[x.at@[n].dev as int][x.at@[n].graph as int].before().contains((c, b)),
    ensures
        !runs_fit(s, rec, x),
{
    if runs_fit(s, rec, x) {
        reveal(runs_fit);
        reveal(keeps_after);
    }
}

/// A slice whose graph its device's handle did not capture does not fit. A graph of another device
/// put into this device's list is one such.
proof fn lemma_graph_not_captured<B: Backend>(
    s: Sides<B>,
    rec: (nat, InvocationFrame, Seq<EventWork>),
    x: ReplaySlices<B>,
    n: int,
)
    requires
        0 <= n < x.at@.len(),
        !s.devices()[x.at@[n].dev as int].view().captured.contains_key(
            B::graph_id(&x.graphs@[x.at@[n].dev as int][x.at@[n].graph as int].graph()),
        ),
    ensures
        !runs_fit(s, rec, x),
{
    if runs_fit(s, rec, x) {
        reveal(runs_fit);
        let a = x.at@[n];
        x.graphs@[a.dev as int][a.graph as int].lemma_of(s.devices()[a.dev as int].view());
    }
}

/// **A graph of device `d2` in the list of another device does not fit**, even when the slice's own
/// device captured a graph with the same id: a graph names the handle that captured it.
proof fn lemma_graph_of_another_device<B: Backend>(
    s: Sides<B>,
    rec: (nat, InvocationFrame, Seq<EventWork>),
    x: ReplaySlices<B>,
    n: int,
    d2: int,
)
    requires
        s.inv(),
        0 <= n < x.at@.len(),
        0 <= d2 < s.devices().len() && d2 != x.at@[n].dev,
        x.graphs@[x.at@[n].dev as int][x.at@[n].graph as int].of(s.devices()[d2].view()),
    ensures
        !runs_fit(s, rec, x),
{
    if runs_fit(s, rec, x) {
        reveal(runs_fit);
        let a = x.at@[n];
        let g = x.graphs@[a.dev as int][a.graph as int];
        g.lemma_of(s.devices()[a.dev as int].view());
        g.lemma_of(s.devices()[d2].view());
        s.lemma_owners_apart();
    }
}

/// With no slice, any record fits, and only a list with no launch is covered.
proof fn lemma_no_slice<B: Backend>(
    s: Sides<B>,
    rec: (nat, InvocationFrame, Seq<EventWork>),
    x: ReplaySlices<B>,
)
    requires
        x.at@.len() == 0,
    ensures
        runs_fit(s, rec, x),
        slices_cover(rec.2, x.at@) <==> forall|i: int|
            0 <= i < rec.2.len() ==> !((#[trigger] rec.2[i]).work is Launch),
{
    reveal(runs_fit);
    reveal(slices_cover);
}

/// A list of launches, the first `mid` on one GPU and the rest on another: its two slices cover it;
/// either one alone does not, nor do the two in the wrong order.
proof fn lemma_one_of_two_missing(ws: Seq<EventWork>, a: RunAt, b: RunAt)
    requires
        a.lo == 0 && a.lo < a.hi && a.hi == b.lo && b.lo < b.hi && b.hi == ws.len(),
        a.dev != b.dev,
        forall|i: int| 0 <= i < ws.len() ==> (#[trigger] ws[i]).work is Launch,
    ensures
        slices_cover(ws, seq![a, b]),
        !slices_cover(ws, seq![a]),
        !slices_cover(ws, seq![b]),
        !slices_cover(ws, seq![b, a]),
{
    reveal(slices_cover);
    let both = seq![a, b];
    assert forall|i: int| 0 <= i < ws.len() && (#[trigger] ws[i]).work is Launch implies exists|
        n: int,
    |
        0 <= n < both.len() && (#[trigger] both[n]).lo <= i < both[n].hi by {
        if i < a.hi {
            assert(both[0].lo <= i < both[0].hi);
        } else {
            assert(both[1].lo <= i < both[1].hi);
        }
    }
    assert(ws[b.lo as int].work is Launch);
    assert(ws[0].work is Launch);
    assert(seq![b, a][0].hi > seq![b, a][1].lo);
}

} // verus!
