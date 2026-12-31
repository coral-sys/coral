//! **What is on the copy stream in a session's run**: only copies between a GPU and the host's
//! memory (`lemma_session_copy_stream`).
//!
//! An entry that is not on the steps' queue was placed by an item that copies into a host cache
//! slot or out of one (`lemma_off_step_stream_item`), so its record's plan is one that copies. The
//! plan's kind gives what the core requires of such an entry: the plan was opened with no event
//! that states a fact or needs one (`says_no_word`), each item is one copy by the driver between
//! the GPU and a host (`item_copies`), and by the check of copies none of its views loads an index
//! word. If verified startup put the copies on the copy stream, each event of every plan is one
//! launch (`copy_stream_eligible`).
//!
//! The lemmas read the session's own state (`session_runs`) and use no trusted statement about
//! devices. Nothing here reads the numbers of the two queues. That an entry is on the copy stream
//! only if verified startup chose that comes from one flag of the session
//! (`Sides::uses_copy_stream`).
#[cfg(verus_keep_ghost)]
use {
    super::planned_code::gpu_entry,
    crate::session::{
        control::{
            built::built,
            item_lines::{lemma_item_copies, lemma_item_lines},
            planned::{lemma_planned_alone, lemma_planned_at, runs_subs},
        },
        opened_ok::{lemma_opened_copies, lemma_opened_hosts, lemma_opened_plan, plan_ok},
        opened_plans::{copy_stream_eligible::copy_stream_eligible, says_no_word},
        producer::{lemma_holds_run, lemma_steps_shape},
        session_run::{lemma_session_runs, session_runs, SessionParts},
    },
    coral_runtime_table_checks::staged_facts::table_open::contract_at,
    coral_runtime_runner::runner::{
        order::{
            parts::{log_on_queues, logs_on_streams, on_queues},
            two_queues::{
                copy_stream_needs_lone_launches, off_step_stream, copies_plain, lone_launches,
            },
        },
        record::{
            on_queue::lemma_off_step_stream_item as lemma_item_off_step_stream,
            entry_matches_event,
            kept::lemma_logged_entry,
            lemma_device_owner, lemma_item_parts,
            listed::{lemma_listed_entries, owners::lemma_listed_number},
            log_of, occurrence, owner_id, owner_in, LogOwner,
        },
        sides::Sides,
    },
    coral_plan_ir::{
        data::DeploymentData,
        facts::{lemma_event_den, lemma_launch_den},
    },
    coral_plan_devices::{
        copy::{copies_ok, meets::fixed::lemma_peer_no_index_words},
        devices::{lemma_contract_den, lemma_plan_den, lemma_unit_contract},
    },
    coral_runtime_plugin::plugin::backend::{Backend, HostKernel},
    coral_theorems::execution::run::plan_edges::reads_a_fact,
    coral_spec::execution::plan_verifier::{
        contract_of, is_host, launched_on, plan_unit, Deployment, SemanticsEnv,
    },
    coral_spec::execution::kernel_contract::{views_index_words, ContractId},
    coral_spec::execution::memory::{Addr, Args, DeviceId},
    coral_spec::execution::run::*,
};
use vstd::prelude::*;

verus! {

/// The index of the device whose log is that of GPU `dev`.
proof fn lemma_row_of<B: Backend>(s: Sides<B>, d: Deployment, r: Run, dev: DeviceId) -> (x: usize)
    requires
        s.logs_are(r.logs),
        forall|j: int|
            0 <= j < s.hosts().len() ==> is_host(d.devices, (#[trigger] s.hosts()[j]).host()),
        r.logs.contains_key(dev) && !is_host(d.devices, dev),
    ensures
        x < s.devices().len(),
        log_of(s, LogOwner::Device(x)) == r.logs[dev] && owner_id(s, LogOwner::Device(x)) == dev
            && owner_in(s, LogOwner::Device(x)),
{
    reveal(Sides::logs_are);
    s.lemma_counts();
    let ds = s.devices();
    let x = choose|x: int| 0 <= x < ds.len() && #[trigger] ds[x].view().device == dev;
    lemma_device_owner(s, x as usize);
    x as usize
}

/// **The item of an entry on the copy stream**: the entry is an `Op` of item `qi.1` of record
/// `qi.0`, which copies into a host cache slot or out of one. So the record's plan is one that
/// copies.
pub proof fn lemma_off_step_stream_item<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    r: Run,
    dev: DeviceId,
    n: int,
) -> (qi: (int, int))
    requires
        session_runs(h, pe, h.opened.1.raw.den(), r),
        gpu_entry(h.opened.1.raw.den(), r, dev, n),
        off_step_stream(r.logs[dev][n]),
    ensures
        r.logs[dev][n] is Op,
        0 <= qi.0 < h.lists.0.len() && 0 <= qi.1 < h.lists.0[qi.0].ws.len(),
        h.lists.0[qi.0].k == qi.0 && r.logs[dev][n]->Op_at == occurrence(
            h.lists.0[qi.0].k,
            h.lists.0[qi.0].ws[qi.1],
        ),
        owner_id(h.sides, h.lists.0[qi.0].ws[qi.1].owner) == dev,
        h.lists.0[qi.0].ws[qi.1].work is Keep || h.lists.0[qi.0].ws[qi.1].work is RestoreCopy,
        r.invocations[qi.0].plan < h.opened.0.spec_plans().len() && r.invocations[qi.0].plan
            == h.lists.2[qi.0].plan,
        h.opened.0.spec_plans()[r.invocations[qi.0].plan as int].spec_plan_invocation_kind() is Copies,
{
    let d = h.opened.1.raw.den();
    let (s, l) = (r.logs[dev][n], h.lists);
    lemma_session_runs(h, pe, d, r);
    lemma_holds_run(&h.sides, &h.steps, d, r);
    assert(s is Op) by {
        reveal(logs_on_streams);
        reveal(log_on_queues);
        assert(on_queues(r.logs[dev][n], true));
    }
    lemma_listed_entries(h.host, h.sides, l, d);
    let owner = LogOwner::Device(lemma_row_of(h.sides, d, r, dev));
    lemma_logged_entry(h.host, h.sides, l.0, l.1, owner, n);
    let recs = l.0;
    let (q, i) = choose|q: int, i: int|
        #![trigger recs[q].placed[i]]
        0 <= q < recs.len() && 0 <= i < recs[q].placed.len() && i < recs[q].held.len() && i
            < recs[q].ws.len() && recs[q].placed[i] == (owner, n as nat) && recs[q].ws[i].owner
            == owner && entry_matches_event(
            h.host,
            (recs[q].k, recs[q].frame, recs[q].ws),
            i,
            (h.sides.sid(), owner_id(h.sides, owner), h.sides.uses_copy_stream()),
            log_of(h.sides, owner)[n],
            recs[q].held[i],
            recs[q].left,
        );
    let w = recs[q].ws[i];
    assert(entry_has(s, occurrence(recs[q].k, w))) by {
        reveal(entry_matches_event);
    }
    assert(s->Op_at == occurrence(recs[q].k, w)) by {
        reveal(entry_has);
    }
    assert(w.work is Keep || w.work is RestoreCopy) by {
        reveal(entry_matches_event);
        lemma_item_off_step_stream(h.sides.uses_copy_stream(), w.work, s);
    }
    lemma_planned_at(d, r, h.sides, h.host, h.opened.0, l, q);
    lemma_planned_alone(d, h.sides, h.host, h.opened.0, (l.0, l.2), q, i);
    lemma_opened_hosts::<B, K>(h.opened.0, h.opened.1, h.host.0);
    assert(r.invocations[q].plan < d.plans.len()) by {
        reveal(built);
    }
    (q, i)
}

/// Event `j` of unit `u` of plan `p`, one launch with a peer, states no fact and needs none if the
/// plan has no such event (`says_no_word`), and none of its views loads an index word.
proof fn lemma_plain_event(dd: DeploymentData, p: int, u: int, j: int, args: Args)
    requires
        copies_ok(dd) && says_no_word(dd, p),
        0 <= p < dd.plans@.len() && 0 <= u < dd.den().plans[p].units.len(),
        dd.den().contracts.contains_key(plan_unit(dd.den(), p as nat, u).contract),
        0 <= j < contract_of(dd.den(), p as nat, u).events.len(),
        contract_of(dd.den(), p as nat, u).events[j].launches.len() == 1 && contract_of(
            dd.den(),
            p as nat,
            u,
        ).events[j].launches[0].peer is Some,
    ensures
        ({
            let e = contract_of(dd.den(), p as nat, u).events[j];
            &&& e.int_pre.len() == 0 && e.int_post.len() == 0
            &&& views_index_words(args, e.reads) == ISet::<Addr>::empty() && views_index_words(
                args,
                e.writes,
            ) == ISet::<Addr>::empty()
        }),
{
    let d = dd.den();
    assert(d.plans[p] == dd.plans@[p].den());
    lemma_plan_den(dd.plans@[p]);
    assert(d.plans[p].units[u] == dd.plans@[p].units@[u].den());
    let c = dd.plans@[p].units@[u].contract.0;
    assert(plan_unit(d, p as nat, u).contract == ContractId(c as nat));
    assert(c < dd.contracts@.len());
    lemma_unit_contract(dd, p, u);
    let k = contract_at(dd, p, u);
    assert(k == dd.contracts@[c as int]);
    lemma_contract_den(k);
    lemma_event_den(k.events@[j]);
    lemma_launch_den(k.events@[j].launches@[0]);
    assert(k.events@[j].int_pre@.len() == 0 && k.events@[j].int_post@.len() == 0) by {
        reveal(says_no_word);
    }
    lemma_peer_no_index_words(dd, c as int, (j, 0), args);
}

/// **Every entry on a session's copy stream is a copy by the driver** between that GPU and a host.
/// No word of memory determines what it copies, and its event states no fact and needs none.
proof fn lemma_session_copies_plain<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    r: Run,
)
    requires
        session_runs(h, pe, h.opened.1.raw.den(), r),
    ensures
        copies_plain(h.opened.1.raw.den(), r),
{
    let d = h.opened.1.raw.den();
    reveal(copies_plain);
    assert forall|dev: DeviceId, n: int|
        r.logs.contains_key(dev) && !is_host(d.devices, dev) && 0 <= n < r.logs[dev].len()
            && off_step_stream(#[trigger] r.logs[dev][n]) implies {
        &&& may_use_copy_stream(d, r, dev, r.logs[dev][n])
        &&& event_of(d, r, r.logs[dev][n]->Op_at).int_post.len() == 0 && !reads_a_fact(
            d,
            r,
            r.logs[dev][n]->Op_at,
        )
    } by {
        assert(gpu_entry(d, r, dev, n));
        lemma_one_plain(h, pe, r, dev, n);
    }
}

/// `lemma_session_copies_plain` for one entry.
proof fn lemma_one_plain<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    r: Run,
    dev: DeviceId,
    n: int,
)
    requires
        session_runs(h, pe, h.opened.1.raw.den(), r),
        gpu_entry(h.opened.1.raw.den(), r, dev, n),
        off_step_stream(r.logs[dev][n]),
    ensures
        may_use_copy_stream(h.opened.1.raw.den(), r, dev, r.logs[dev][n]),
        event_of(h.opened.1.raw.den(), r, r.logs[dev][n]->Op_at).int_post.len() == 0,
        !reads_a_fact(h.opened.1.raw.den(), r, r.logs[dev][n]->Op_at),
{
    let dd = h.opened.1.raw;
    let d = dd.den();
    let e = r.logs[dev][n]->Op_at;
    let (q, i) = lemma_off_step_stream_item(h, pe, r, dev, n);
    lemma_session_runs(h, pe, d, r);
    let (l, w) = ((h.lists.0, h.lists.2), h.lists.0[q].ws[i]);
    lemma_holds_run(&h.sides, &h.steps, d, r);
    lemma_steps_shape(d, r);
    lemma_item_parts(h.sides, h.lists.0[q].k, w);
    lemma_planned_at(d, r, h.sides, h.host, h.opened.0, h.lists, q);
    lemma_listed_number(h.host, h.sides, h.lists, d);
    assert(r.invocations[q].args == l.1[q].args) by {
        reveal(runs_subs);
    }
    lemma_item_lines(d, h.sides, (h.host, h.opened.0), l, r, (q, i), arbitrary());
    lemma_item_copies(d, h.sides, (h.host, h.opened.0), l, (q, i));
    let (p, ev) = (r.invocations[q].plan as int, event_of(d, r, e));
    assert(is_event(d, r, e));
    assert(ev.launches.len() == 1 && ev.launches[0].peer is Some && peer_is_host(
        d,
        ev.launches[0],
    ));
    assert(ev.launches[0].device == dev) by {
        assert(launched_on(ev, dev));
    }
    lemma_opened_plan::<B, K>(h.opened.0, h.opened.1, h.host.0, p);
    assert(says_no_word(dd, p)) by {
        reveal(plan_ok);
    }
    lemma_plain_event(dd, p, e.unit as int, e.local as int, r.invocations[q].args);
    reveal(reads_a_fact);
}

/// **If something is on the copy stream, each event of every plan is one launch.** An entry is
/// there only in a session that uses the copy stream (`Sides::lemma_none_off_step_stream`), and
/// verified startup allows that only for such plans.
proof fn lemma_session_copy_stream_needs_lone_launches<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    r: Run,
)
    requires
        session_runs(h, pe, h.opened.1.raw.den(), r),
    ensures
        copy_stream_needs_lone_launches(h.opened.1.raw.den(), r),
{
    let d = h.opened.1.raw.den();
    reveal(copy_stream_needs_lone_launches);
    if exists|dev: DeviceId, n: int|
        r.logs.contains_key(dev) && !is_host(d.devices, dev) && 0 <= n < r.logs[dev].len()
            && off_step_stream(#[trigger] r.logs[dev][n]) {
        let (dev, n) = choose|dev: DeviceId, n: int|
            r.logs.contains_key(dev) && !is_host(d.devices, dev) && 0 <= n < r.logs[dev].len()
                && off_step_stream(#[trigger] r.logs[dev][n]);
        lemma_session_runs(h, pe, d, r);
        assert(h.opened.0.spec_uses_copy_stream()) by {
            lemma_holds_run(&h.sides, &h.steps, d, r);
            if !h.sides.uses_copy_stream() {
                h.sides.lemma_none_off_step_stream(r);
            }
        }
        lemma_opened_copies::<B, K>(h.opened.0, h.opened.1, h.host.0);
        reveal(copy_stream_eligible);
        assert(lone_launches(d));
    }
}

/// **What is on the copy stream, and that each event is one launch if a GPU uses that stream.**
/// This rests only on what verified startup checked about the plans and on the session's list and
/// logs.
pub proof fn lemma_session_copy_stream<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
)
    requires
        session_runs(h, pe, d, r),
    ensures
        copies_plain(d, r) && copy_stream_needs_lone_launches(d, r),
{
    lemma_session_runs(h, pe, d, r);
    lemma_session_copies_plain(h, pe, r);
    lemma_session_copy_stream_needs_lone_launches(h, pe, r);
}

} // verus!
