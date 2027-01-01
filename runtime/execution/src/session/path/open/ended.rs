//! **Which devices a refused startup closed** (`closes`): those that `PathParts::open` was given,
//! handle by handle. Before the refusal a handle may have allocated memory and captured graphs. It
//! stays the same handle, and nothing is submitted while a path opens.
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::memory::{handle_gave_memory, handles_gave_memory},
    coral_runtime_runner::runner::runs::only_captured,
    coral_runtime_plugin::plugin::arena::{all_ended, closed_with, ended, ArenaRefusedAndClosed},
    coral_runtime_plugin::plugin::backend::{same_handle, Backend, FaultAt, HandleView},
    coral_runtime_plugin::plugin::close::{at_rest, Closed},
};

verus! {

/// `v1` is the handle `v0` after its close: the same handle, with all its submissions retired and
/// no live graph.
// verus-lint: allow(no-new-open-spec): equations; what a session reads of one closed device
pub open spec fn same_closed(v0: HandleView, v1: HandleView) -> bool {
    &&& v1.device == v0.device && v1.sid == v0.sid && v1.number == v0.number && v1.joins == v0.joins
    &&& v1.settled && v1.retired == v1.log.len() && v1.graph_comms.dom().is_empty()
}

/// **`c` is the close of the handles `devs`**, each once, in their order.
#[verifier::opaque]
pub open spec fn closes<B: Backend>(devs: Seq<B>, c: Closed) -> bool {
    c.views().len() == devs.len() && forall|i: int|
        0 <= i < devs.len() ==> same_closed((#[trigger] devs[i]).view(), c.views()[i])
}

/// The handles `devs` were closed, or a fault came back for them.
// verus-lint: allow(no-new-open-spec): one implication over closes
pub open spec fn closed_or_fault<B: Backend>(devs: Seq<B>, r: Result<Closed, FaultAt>) -> bool {
    r matches Ok(c) ==> closes(devs, c)
}

/// **`now` are the handles `devs` at another time**, one by one in their order: each keeps its
/// device, session, number, joins and programs.
#[verifier::opaque]
pub open spec fn same_devices<B: Backend>(devs: Seq<B>, now: Seq<B>) -> bool {
    now.len() == devs.len() && forall|i: int|
        0 <= i < devs.len() ==> {
            let (v0, v1) = ((#[trigger] devs[i]).view(), now[i].view());
            v1.device == v0.device && v1.sid == v0.sid && v1.number == v0.number && v1.joins
                == v0.joins && v1.programs == v0.programs
        }
}

/// If the arena's refusal `x` closed `now`, the handles `devs` after they allocated memory, then it
/// closed `devs`.
pub(super) proof fn lemma_arena_closed<B: Backend>(
    devs: Seq<B>,
    now: Seq<B>,
    x: ArenaRefusedAndClosed,
)
    requires
        handles_gave_memory(devs, now) && closed_with(now, x),
    ensures
        closed_or_fault(devs, x.1),
{
    if x.1 is Ok {
        let c = x.1->Ok_0;
        reveal(handles_gave_memory);
        reveal(all_ended);
        reveal(closes);
        assert forall|i: int| 0 <= i < devs.len() implies same_closed(
            (#[trigger] devs[i]).view(),
            c.views()[i],
        ) by {
            assert(handle_gave_memory(devs[i].view(), now[i].view()));
            assert(ended(now[i].view(), c.views()[i]));
            reveal(at_rest);
        }
    }
}

/// The handles `now` are `devs`, after they allocated memory (`was`) and graphs were captured on
/// them.
pub(super) proof fn lemma_sides_same<B: Backend>(devs: Seq<B>, was: Seq<B>, now: Seq<B>)
    requires
        handles_gave_memory(devs, was) && now.len() == was.len(),
        forall|i: int|
            0 <= i < was.len() ==> only_captured((#[trigger] was[i]).view(), now[i].view()),
    ensures
        same_devices(devs, now),
{
    reveal(same_devices);
    reveal(handles_gave_memory);
    reveal(only_captured);
    reveal(same_handle);
    assert forall|i: int| 0 <= i < devs.len() implies {
        let (v0, v1) = ((#[trigger] devs[i]).view(), now[i].view());
        v1.device == v0.device && v1.sid == v0.sid && v1.number == v0.number && v1.joins == v0.joins
            && v1.programs == v0.programs
    } by {
        assert(handle_gave_memory(devs[i].view(), was[i].view()));
        assert(only_captured(was[i].view(), now[i].view()));
    }
}

/// If `c` closed `now`, the handles `devs` after they allocated memory (`was`) and captured graphs,
/// then it closed `devs`.
pub(super) proof fn lemma_sides_closed<B: Backend>(
    devs: Seq<B>,
    was: Seq<B>,
    now: Seq<B>,
    c: Closed,
)
    requires
        handles_gave_memory(devs, was) && now.len() == was.len() && c.views().len() == now.len(),
        forall|i: int|
            0 <= i < was.len() ==> only_captured((#[trigger] was[i]).view(), now[i].view()),
        forall|i: int| 0 <= i < now.len() ==> at_rest(now[i].view(), #[trigger] c.views()[i]),
    ensures
        closes(devs, c),
{
    reveal(handles_gave_memory);
    reveal(closes);
    assert forall|i: int| 0 <= i < devs.len() implies same_closed(
        (#[trigger] devs[i]).view(),
        c.views()[i],
    ) by {
        assert(handle_gave_memory(devs[i].view(), was[i].view()));
        assert(only_captured(was[i].view(), now[i].view()));
        assert(at_rest(now[i].view(), c.views()[i]));
        reveal(only_captured);
        reveal(same_handle);
        reveal(at_rest);
    }
}

/// `same_devices` is reflexive.
pub proof fn lemma_devices_same<B: Backend>(devs: Seq<B>)
    ensures
        same_devices(devs, devs),
{
    reveal(same_devices);
}

/// `same_devices` is transitive.
pub proof fn lemma_devices_trans<B: Backend>(a: Seq<B>, b: Seq<B>, c: Seq<B>)
    requires
        same_devices(a, b) && same_devices(b, c),
    ensures
        same_devices(a, c),
{
    reveal(same_devices);
    assert forall|i: int| 0 <= i < a.len() implies {
        let (v0, v1) = ((#[trigger] a[i]).view(), c[i].view());
        v1.device == v0.device && v1.sid == v0.sid && v1.number == v0.number && v1.joins == v0.joins
            && v1.programs == v0.programs
    } by {
        assert(b[i].view().number == a[i].view().number);
    }
}

/// The same handles belong to the same sessions.
pub proof fn lemma_devices_session<B: Backend>(devs: Seq<B>, now: Seq<B>)
    requires
        same_devices(devs, now),
    ensures
        now.len() == devs.len(),
        forall|i: int|
            #![trigger devs[i]]
            #![trigger now[i]]
            0 <= i < devs.len() ==> now[i].view().sid == devs[i].view().sid,
{
    reveal(same_devices);
}

/// `same_devices` is symmetric.
pub proof fn lemma_devices_back<B: Backend>(a: Seq<B>, b: Seq<B>)
    requires
        same_devices(a, b),
    ensures
        same_devices(b, a),
{
    reveal(same_devices);
    assert forall|i: int| 0 <= i < b.len() implies {
        let (v0, v1) = ((#[trigger] b[i]).view(), a[i].view());
        v1.device == v0.device && v1.sid == v0.sid && v1.number == v0.number && v1.joins == v0.joins
            && v1.programs == v0.programs
    } by {
        assert(a[i].view().number == b[i].view().number);
    }
}

/// A close of the handles at one time is a close of them at any other time.
pub proof fn lemma_closes_same<B: Backend>(devs: Seq<B>, now: Seq<B>, c: Closed)
    requires
        same_devices(devs, now) && closes(now, c),
    ensures
        closes(devs, c),
{
    reveal(same_devices);
    reveal(closes);
    assert forall|i: int| 0 <= i < devs.len() implies same_closed(
        (#[trigger] devs[i]).view(),
        c.views()[i],
    ) by {
        assert(same_closed(now[i].view(), c.views()[i]));
    }
}

/// If `c` found each of the handles `devs` at rest, it is their close.
pub proof fn lemma_rest_closes<B: Backend>(devs: Seq<B>, c: Closed)
    requires
        c.views().len() == devs.len() && forall|i: int|
            0 <= i < devs.len() ==> at_rest(devs[i].view(), #[trigger] c.views()[i]),
    ensures
        closes(devs, c),
{
    reveal(closes);
    assert forall|i: int| 0 <= i < devs.len() implies same_closed(
        (#[trigger] devs[i]).view(),
        c.views()[i],
    ) by {
        assert(at_rest(devs[i].view(), c.views()[i]));
        reveal(at_rest);
        assert(c.views()[i].graph_comms.dom() =~= ISet::empty());
    }
}

} // verus!
