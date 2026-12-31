//! **A replay in the session's logs fits the example** (`lemma_replay_fits`): it runs a graph that
//! the GPU captured, it lists launches of one listed record in order, and the node of each is the
//! call that the example's event made. Which of the plan's launches one graph holds is the engine's
//! choice, and nothing here asks for it.
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_execution::session::path::view::PathView,
    coral_runtime_execution::session::producer::{captures_are, lemma_captured_at},
    coral_runtime_runner::runner::graph::{run_launches, RunEvent},
    coral_runtime_runner::runner::record::{
        built_of::lemma_owner_in_lines,
        captures_of, events_in_order,
        kept::{lemma_logged_replay, InvocationSubmission},
        lemma_device_owner, lemma_host_owner,
        listed::{lemma_listed_entries, listed},
        log_of, occurrence,
        replayed::{
            event_launches, joins_forward, lemma_event_launches, lemma_replay_lists_forward,
            lemma_replay_lists_on, lemma_replay_lists_order, lemma_replay_matches,
            lemma_replay_run, run_is_built,
        },
        replay_of, owner_id, owner_in, run_of_record, run_refs, LogOwner,
    },
    coral_kernel_host::fill::FillKernel,
    coral_runtime_plugin::plugin::backend::{frame_args, Backend},
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
    super::deploy::*,
    super::fit::*,
    super::like::*,
    super::plans::*,
    super::run::*,
    super::world::*,
    vstd::view::View as _,
};
use vstd::prelude::*;

verus! {

/// The call that event `j`'s launch asks for is the one that the example made.
proof fn lemma_matched(r: Run, j: nat, s: Sent)
    requires
        runs_on(one_d()) && steps_like(r),
        j < n_events(),
        sent_matches(one_d(), r, ref_of(j), 0, s),
    ensures
        s == sent_of(j),
{
    hide(one_d);
    let d = one_d();
    lemma_event_at(j);
    lemma_event_in(d, r, j);
    reveal(sent_matches);
    let (l, a, m, z) = (event_in(d, j).launches[0], run_args(record_of(j)), run_mem(j), sent_of(j));
    assert(received(l, a, m) == z.words && s.words == z.words);
    assert(comm_at(event_in(d, j).launches, 0) is None);
    assert(s.grid =~= z.grid) by {
        assert forall|g: int| 0 <= g < z.grid.len() implies s.grid[g] == z.grid[g] by {
            assert(eval_affine(m, a, Seq::empty(), l.grid[g]) == Some(z.grid[g]));
        }
    }
    assert(s.block =~= z.block) by {
        assert forall|g: int| 0 <= g < z.block.len() implies s.block[g] == z.block[g] by {
            assert(eval_affine(m, a, Seq::empty(), l.block[g]) == Some(z.block[g]));
        }
    }
}

/// A launch item of record `k`: its launches are its event's.
proof fn lemma_item_launches<B: Backend>(p: PathView<B, FillKernel>, r: Run, k: nat, i: int)
    requires
        path_facts(p, r),
        k < n_records() && 0 <= i < p.lists.0[k as int].ws.len(),
        ({
            let x = p.lists.0[k as int];
            event_launches((x.k, x.frame, x.ws), i).len() > 0
        }),
    ensures
        ({
            let x = p.lists.0[k as int];
            let e = occurrence(x.k, x.ws[i]);
            let j = index_of(e);
            &&& x.k == k && e.step == k && run_part(e, row_of(j)) && e == ref_of(j) && j
                < n_events() && !is_upload_at(j)
            &&& event_launches((x.k, x.frame, x.ws), i) == event_in(one_d(), j).launches
                && event_in(one_d(), j).launches.len() == 1
            &&& event_in(one_d(), j).launches[0].device == row_of(j)
        }),
{
    hide(one_d);
    let x = p.lists.0[k as int];
    lemma_event_launches((x.k, x.frame, x.ws), i);
    lemma_item(p, r, k, i);
    lemma_work_like(p, r, k, i);
    reveal(work_like);
    let j = event_at(k, x.ws[i].unit as nat);
    lemma_unit_at(k, x.ws[i].unit as nat);
    assert(runs_on(one_d()) && steps_like(r)) by {
        reveal(path_facts);
    }
    lemma_event_in(one_d(), r, j);
}

/// The whole of record `k` was built from its plan: its arguments, and each launch item's launches.
proof fn lemma_record_built<B: Backend>(
    p: PathView<B, FillKernel>,
    r: Run,
    k: nat,
    first: int,
    n: nat,
)
    requires
        path_facts(p, r),
        k < n_records() && 0 <= first && first + n <= p.lists.0[k as int].ws.len() && 0 < n,
    ensures
        ({
            let x = p.lists.0[k as int];
            run_is_built(one_d(), r, (x.k, x.frame, x.ws), first, n)
        }),
{
    hide(one_d);
    let x = p.lists.0[k as int];
    let rec = (x.k, x.frame, x.ws);
    assert(runs_on(one_d()) && steps_like(r)) by {
        reveal(path_facts);
    }
    lemma_work_like(p, r, k, first);
    lemma_run_record(k);
    assert forall|e: int| first <= e < first + n && x.ws[e].work is Launch implies event_of(
        one_d(),
        r,
        #[trigger] occurrence(x.k, x.ws[e]),
    ).launches == event_launches(rec, e) by {
        lemma_event_launches(rec, e);
        lemma_item(p, r, k, e);
        lemma_work_like(p, r, k, e);
        reveal(work_like);
        lemma_event_in(one_d(), r, event_at(k, x.ws[e].unit as nat));
    }
    reveal(run_is_built);
}

/// Item `i` of a replay `e` of record `k`, whose events are the record's from `first` on: it is the
/// one launch of the example's event, and its node is the call that this event made.
proof fn lemma_replay_item<B: Backend>(
    p: PathView<B, FillKernel>,
    r: Run,
    k: nat,
    fr: (int, Seq<RunEvent>),
    dev: DeviceId,
    e: Submission,
    i: int,
)
    requires
        path_facts(p, r) && k < n_records(),
        e is Replay && 0 <= i < e->Replay_launches.len() && replay_ok(one_d(), r, dev, e),
        0 <= fr.0 && fr.0 + fr.1.len() <= p.lists.0[k as int].ws.len(),
        ({
            let x = p.lists.0[k as int];
            let rec = (x.k, x.frame, x.ws);
            &&& events_in_order(rec.0, rec.2) && run_of_record(rec, fr.0, fr.1, dev)
            &&& e->Replay_launches == run_launches(
                run_refs(rec, fr.0, fr.1.len()),
                fr.1,
                fr.1.len() as int,
            )
        }),
    ensures
        ({
            let (at, node_of, c) = (
                e->Replay_launches,
                e->Replay_node_of,
                r.captured[(dev, e->Replay_graph)],
            );
            &&& replays_event(at[i], dev, k)
            &&& node_of[i] < c.nodes.len() && c.nodes[node_of[i] as int] == sent_of(
                index_of(at[i].0),
            )
        }),
{
    hide(one_d);
    let x = p.lists.0[k as int];
    let (at, node_of, c) = (
        e->Replay_launches,
        e->Replay_node_of,
        r.captured[(dev, e->Replay_graph)],
    );
    assert(runs_on(one_d()) && steps_like(r)) by {
        reveal(path_facts);
    }
    let v = lemma_replay_lists_on((x.k, x.frame, x.ws), fr.0, fr.1, dev, e, i);
    lemma_item_launches(p, r, k, v);
    assert(sent_matches(one_d(), r, at[i].0, 0, c.nodes[node_of[i] as int]) && node_of[i]
        < c.nodes.len()) by {
        reveal(replay_ok);
    }
    lemma_matched(r, index_of(at[i].0), c.nodes[node_of[i] as int]);
}

/// **Where the session has entry `n` of row `owner`, a replay**: of which record it is, from which
/// event on, and what the GPU's calls were. All that the session's lists say of it is used here.
proof fn lemma_replay_placed<B: Backend>(
    p: PathView<B, FillKernel>,
    r: Run,
    owner: LogOwner,
    n: int,
) -> (z: (nat, (int, Seq<RunEvent>)))
    requires
        path_facts(p, r) && captures_are(&p.sides, r),
        owner_in(p.sides, owner),
        0 <= n < log_of(p.sides, owner).len() && log_of(p.sides, owner)[n] is Replay,
    ensures
        ({
            let (k, fr, e, dev) = (z.0, z.1, log_of(p.sides, owner)[n], owner_id(p.sides, owner));
            let x = p.lists.0[k as int];
            let rec = (x.k, x.frame, x.ws);
            &&& k < n_records() && 0 <= fr.0 && fr.0 + fr.1.len() <= x.ws.len()
            &&& events_in_order(rec.0, rec.2) && run_of_record(rec, fr.0, fr.1, dev)
            &&& e->Replay_launches == run_launches(
                run_refs(rec, fr.0, fr.1.len()),
                fr.1,
                fr.1.len() as int,
            )
            &&& joins_forward(e, run_refs(rec, fr.0, fr.1.len()))
            &&& replay_ok(one_d(), r, dev, e) && dev == DeviceId(1) && r.captured.contains_key(
                (dev, e->Replay_graph),
            )
        }),
{
    hide(one_d);
    let d = one_d();
    let (recs, reads, subs) = p.lists;
    let (s, e) = (p.sides, log_of(p.sides, owner)[n]);
    if owner is Host {
        lemma_no_replay(p, r, owner, n);
    }
    assert(s.inv() && listed(p.host, s, p.lists, d) && state_like(p) && runs_on(d) && steps_like(r))
        by {
        reveal(path_facts);
    }
    assert(coral_runtime_runner::runner::record::kept::entries_placed(p.host, s, recs, reads)) by {
        reveal(listed);
    }
    let qi = lemma_logged_replay(p.host, s, recs, reads, owner, n);
    let (k, x) = (qi.0 as nat, recs[qi.0]);
    assert(record_like(x, k));
    let rec = (x.k, x.frame, x.ws);
    lemma_owner_in_lines(s, owner);
    lemma_device_owner(s, 0);
    let dev = owner_id(s, owner);
    let caps = captures_of(s, owner);
    let (first, run, before) = lemma_replay_run(rec, qi.1, dev, e, caps, x.held);
    lemma_replay_lists_forward(rec, (first, run, before), dev, e, caps, x.held);
    lemma_listed_entries(p.host, s, p.lists, d);
    assert(0 <= first && first + run.len() <= x.ws.len()) by {
        reveal(run_of_record);
    }
    let g = e->Replay_graph;
    assert(caps.contains_key(g)) by {
        reveal(replay_of);
    }
    lemma_captured_at(&s, r, 0, g);
    lemma_record_built(p, r, k, first, run.len());
    lemma_replay_matches((d, r), rec, (first, run, before), dev, e, caps, x.held);
    (k, (first, run))
}

/// **Entry `n` of row `owner`, a replay, fits.**
pub proof fn lemma_replay_fits<B: Backend>(
    p: PathView<B, FillKernel>,
    r: Run,
    owner: LogOwner,
    n: int,
)
    requires
        path_facts(p, r) && captures_are(&p.sides, r),
        owner_in(p.sides, owner),
        0 <= n < log_of(p.sides, owner).len() && log_of(p.sides, owner)[n] is Replay,
    ensures
        replay_fits(r, log_of(p.sides, owner)[n], owner_id(p.sides, owner)),
{
    hide(one_d);
    let (e, dev) = (log_of(p.sides, owner)[n], owner_id(p.sides, owner));
    let (k, fr) = lemma_replay_placed(p, r, owner, n);
    let x = p.lists.0[k as int];
    lemma_replay_lists_order((x.k, x.frame, x.ws), fr.0, fr.1, dev, e);
    let (at, node_of, c) = (
        e->Replay_launches,
        e->Replay_node_of,
        r.captured[(dev, e->Replay_graph)],
    );
    assert(node_of.len() == at.len()) by {
        reveal(replay_ok);
    }
    assert forall|i: int| 0 <= i < at.len() implies replays_event(#[trigger] at[i], dev, k)
        && node_of[i] < c.nodes.len() && c.nodes[node_of[i] as int] == sent_of(
        index_of(at[i].0),
    ) by {
        lemma_replay_item(p, r, k, fr, dev, e, i);
    }
    assert forall|i: int| 0 <= i < at.len() implies #[trigger] node_of[i] < c.nodes.len()
        && c.nodes[node_of[i] as int] == sent_of(index_of(at[i].0)) by {
        assert(replays_event(at[i], dev, k));
    }
    assert forall|i: int, i2: int| 0 <= i < i2 < at.len() implies ref_lt(
        (#[trigger] at[i]).0,
        (#[trigger] at[i2]).0,
    ) by {
        assert(replays_event(at[i], dev, k) && replays_event(at[i2], dev, k));
    }
    if at.len() > 0 {
        assert(replays_event(at[0], dev, k));
    }
}

} // verus!
