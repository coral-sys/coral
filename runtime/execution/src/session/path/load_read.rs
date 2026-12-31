//! **What the fills of the load read, and that a counted record was submitted whole**, from the
//! path's state, for a proof in another crate.
#[cfg(verus_keep_ghost)]
use super::groups::{
    hosts_ran, lemma_run_of, lemma_state, names_right, is_run_of_path, path_state, run_of,
    sent_whole, unit_ran, was_read, load_weights_read,
};
#[cfg(verus_keep_ghost)]
use super::view::PathView;
#[cfg(verus_keep_ghost)]
use crate::session::block_stays::part_given;
#[cfg(verus_keep_ghost)]
use crate::session::pinned_ingress::{fact_given, lemma_fact_given_at};
#[cfg(verus_keep_ghost)]
use crate::session::session_run::{lemma_records_are, records_are};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::{lemma_logged_entry, lemma_logged_replay};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::{lemma_listed_entries, lemma_listed_item};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::replayed::lemma_replay_lists;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{
    captures_of, entry_matches_event, lemma_host_owner, lemma_item_parts, log_of, owner_id,
    run_of_record, LogOwner,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_has, EventRef};
use vstd::prelude::*;

verus! {

/// **Each record has its number, and each one below `next` was submitted whole**: all of them while
/// the devices take work.
pub proof fn lemma_records_whole<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
    ensures
        p.next <= p.lists.0.len() && p.lists.0.len() == p.lists.2.len(),
        forall|q: int| 0 <= q < p.lists.0.len() ==> (#[trigger] p.lists.0[q]).k == q,
        forall|q: int|
            0 <= q < p.next ==> (#[trigger] p.lists.0[q]).placed.len() == p.lists.0[q].ws.len(),
        p.sides.live() ==> p.next == p.lists.0.len(),
{
    lemma_state(p, d);
    lemma_listed_number(p.host, p.sides, p.lists, d);
    assert forall|q: int| 0 <= q < p.next implies (#[trigger] p.lists.0[q]).placed.len()
        == p.lists.0[q].ws.len() by {
        assert(sent_whole(p.lists.0, q));
    }
}

/// Entry `n` of host `j` ran a host unit for event `e`. So it is the entry of a host unit of
/// record `e.step`, which did what the entry keeps.
proof fn lemma_unit_of_entry<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    j: usize,
    n: int,
    e: EventRef,
) -> (i: int)
    requires
        path_state(p, d),
        j < p.sides.hosts().len() && 0 <= n < p.sides.hosts()[j as int].log().len(),
        entry_has(p.sides.hosts()[j as int].log()[n], e),
        n < p.sides.hosts()[j as int].ran().len() && p.sides.hosts()[j as int].ran()[n] is Unit,
    ensures
        e.step < p.lists.0.len(),
        0 <= i < p.lists.0[e.step as int].ws.len() && p.lists.0[e.step as int].ws[i].work is Host,
        p.lists.0[e.step as int].ws[i].work->Host_from@
            == p.sides.hosts()[j as int].ran()[n]->Unit_from,
        p.lists.0[e.step as int].ws[i].work->Host_from.range()@
            == p.sides.hosts()[j as int].ran()[n]->Unit_src,
{
    let (s, l, owner) = (p.sides, p.lists, LogOwner::Host(j));
    lemma_state(p, d);
    lemma_host_owner(s, j);
    lemma_listed_number(p.host, s, l, d);
    lemma_listed_entries(p.host, s, l, d);
    let x = log_of(s, owner)[n];
    if x is Replay {
        let (q, i) = lemma_logged_replay(p.host, s, l.0, l.1, owner, n);
        let rec = (l.0[q].k, l.0[q].frame, l.0[q].ws);
        let (first, run) = lemma_replay_lists(
            rec,
            i,
            owner_id(s, owner),
            x,
            captures_of(s, owner),
            l.0[q].held,
        );
        reveal(run_of_record);
        assert(run[i - first].ix == run[i - first].ix);
        assert(false);
    }
    reveal(entry_has);
    reveal(hosts_ran);
    lemma_logged_entry(p.host, s, l.0, l.1, owner, n);
    if exists|r: int|
        #![trigger l.1[r]]
        0 <= r < l.1.len() && owner == LogOwner::Host(l.1[r].j) && n == l.1[r].n {
        let r = choose|r: int|
            #![trigger l.1[r]]
            0 <= r < l.1.len() && owner == LogOwner::Host(l.1[r].j) && n == l.1[r].n;
        assert(was_read(s, l.1[r]));
        reveal(was_read);
        assert(false);
    }
    let (q, i) = choose|q: int, i: int|
        #![trigger l.0[q].placed[i]]
        0 <= q < l.0.len() && 0 <= i < l.0[q].placed.len() && i < l.0[q].held.len() && i
            < l.0[q].ws.len() && l.0[q].placed[i] == (owner, n as nat) && l.0[q].ws[i].owner
            == owner && entry_matches_event(
            p.host,
            (l.0[q].k, l.0[q].frame, l.0[q].ws),
            i,
            (s.sid(), owner_id(s, owner), s.uses_copy_stream()),
            x,
            l.0[q].held[i],
            l.0[q].left,
        );
    let w = l.0[q].ws[i];
    lemma_listed_item(p.host, s, l, d, q, i);
    assert(w.work is Host);
    lemma_item_parts(s, l.0[q].k, w);
    assert(q == e.step) by {
        reveal(entry_matches_event);
    }
    assert(unit_ran(s, l.0[q], i));
    reveal(unit_ran);
    i
}

/// **For each entry fact of the load plan, a fill of the load read all of its bytes**, at the
/// record's address of the fact's buffer.
pub proof fn lemma_load_read<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    x: int,
) -> (i: int)
    requires
        path_state(p, d) && p.next >= 1,
        0 <= x < p.load.facts.len(),
    ensures
        p.lists.0.len() > 0 && p.lists.2.len() > 0,
        0 <= i < p.lists.0[0].ws.len() && p.lists.0[0].ws[i].work is Host,
        p.lists.0[0].ws[i].work->Host_from@ == p.load.facts[x].1,
        p.lists.0[0].ws[i].work->Host_from.range().addr()
            == p.lists.2[0].args.base[p.load.facts[x].0],
{
    let (s, r) = (p.sides, run_of(d, p.sides, p.lists.2));
    lemma_state(p, d);
    lemma_records_whole(p, d);
    lemma_run_of(p, d);
    assert(load_weights_read(d, r, s.ran(), p.load)) by {
        reveal(path_state);
        reveal(names_right);
        assert(sent_whole(p.lists.0, 0));
    }
    let im = p.load.facts[x];
    assert(fact_given(d, r, s.ran(), im)) by {
        reveal(load_weights_read);
    }
    let (part, at) = lemma_fact_given_at(d, r, s.ran(), im);
    let (h, n, e) = at;
    reveal(part_given);
    let j = s.lemma_ran_only((h, n));
    s.lemma_ran_lens();
    s.lemma_counts();
    assert(r.logs[h] == s.hosts()[j].log()) by {
        s.lemma_logs_are_logs(s.logs());
        reveal(coral_runtime_runner::runner::sides::Sides::logs_are);
    }
    let i = lemma_unit_of_entry(p, d, j as usize, n, e);
    assert(im.1.subrange(0, im.1.len() as int) =~= im.1);
    assert(records_are(p.lists.2, r)) by {
        reveal(is_run_of_path);
    }
    lemma_records_are(p.lists.2, r);
    i
}

} // verus!
