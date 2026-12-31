//! **Replays that break the engine's duty (`replay_ok`) by the order of their graph alone**: two
//! calls that may run at one time, where a rule of the backend wants one to end before the other
//! starts. Said of any graph; the smallest ones are in `tests/skeleton` (`submit_controls`).
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::submit::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// A graph in which call `b` may start before call `a` has ended, one of them a collective, breaks
/// the duty, whatever the entry claims.
proof fn lemma_beside_a_collective_refused(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    s: Submission,
    a: nat,
    b: nat,
)
    requires
        s matches Submission::Replay { graph, .. } && {
            let c = r.captured[(dev, graph)];
            &&& a < b < c.nodes.len() && !node_before(c, a, b)
            &&& c.nodes[a as int].comm is Some || c.nodes[b as int].comm is Some
        },
    ensures
        !replay_ok(d, r, dev, s),
{
    reveal(replay_ok);
    if replay_ok(d, r, dev, s) {
        assert(nothing_beside_a_collective(r.captured[(dev, s->graph)]));
        reveal(nothing_beside_a_collective);
    }
}

/// A graph in which call `b` may start before call `a` has ended, both marked as a vendor
/// library's, breaks the duty, whatever the entry claims.
proof fn lemma_library_calls_at_once_refused(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    s: Submission,
    a: nat,
    b: nat,
)
    requires
        s matches Submission::Replay { graph, .. } && {
            let c = r.captured[(dev, graph)];
            &&& a < b < c.nodes.len() && !node_before(c, a, b)
            &&& c.library.contains(a) && c.library.contains(b)
        },
    ensures
        !replay_ok(d, r, dev, s),
{
    reveal(replay_ok);
    if replay_ok(d, r, dev, s) {
        assert(library_calls_in_line(r.captured[(dev, s->graph)]));
        reveal(library_calls_in_line);
    }
}

} // verus!
