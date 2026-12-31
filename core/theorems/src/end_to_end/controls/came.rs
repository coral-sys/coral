//! Controls of `invocations_sent_and_emissions_read_back`: servers that emitted tokens which no
//! invocation of theirs brought back, and one that left a call out, each refused.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use crate::execution::run::written::lemma_written_shape;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{buffer_bytes, is_host, invocation_exit};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::HostWorkEntry;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Addr, MemAssert, cell_addr, cell_bytes, in_box, view_footprint};
use coral_spec::execution::memory::{DeviceId, Point};
use coral_spec::execution::session::SessionTrace;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{
    emission_read_back, emissions_apart, emissions_read_back, launch_sent, places_apart,
    emission_read_by_host, invocations_sent, emitted_item_counted, emission_items_apart, run_of,
    executions_match_trace,
};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::{release_claim, run_serves, submitted_work_follows_plans};
use coral_spec::serving::request::Served;
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::execution::run::{Emission, EventRef, Run};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_has, event_of, exit_of, is_event, logged};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::{BodyValues, written};
use vstd::prelude::*;

verus! {

/// Submitted work that follows its plans was sent whole, and each output came back from its own
/// invocation, in an item of its own.
proof fn lemma_sent_and_read(t: SessionTrace, w: Served)
    requires
        submitted_work_follows_plans(t, w),
    ensures
        invocations_sent(t.opened.d, w.r, t.upto),
        emissions_read_back(t.opened.d, w.r, t.world.ran, t.upto),
        emissions_apart(t.opened.d, w.r),
{
}

/// Of a claimed trace, both sentences of any run that it can be, in the trace's own words.
proof fn lemma_claimed(t: SessionTrace, w: Served)
    requires
        release_claim(t) && run_of(t, w),
    ensures
        invocations_sent(t.opened.d, w.r, t.upto) && emissions_read_back(
            t.opened.d,
            w.r,
            t.world.ran,
            t.upto,
        ) && emissions_apart(t.opened.d, w.r),
        w.r.emitted == t.emitted && w.r.logs == t.world.logs && w.r.invocations.len()
            == t.submitted_invocations.len(),
        forall|k: int|
            0 <= k < t.submitted_invocations.len() ==> (#[trigger] w.r.invocations[k]).steps
                == t.submitted_invocations[k].steps && w.r.invocations[k].plan
                == t.submitted_invocations[k].plan && w.r.invocations[k].args
                == t.submitted_invocations[k].args,
{
    assert(submitted_work_follows_plans(t, w)) by {
        reveal(release_claim);
        reveal(run_serves);
    }
    lemma_sent_and_read(t, w);
    reveal(run_of);
    reveal(executions_match_trace);
    let b = choose|b: BodyValues|
        w.r.invocations == #[trigger] written(t.opened.d, t.submitted_invocations, w.r.trace, b);
    lemma_written_shape(t.opened.d, t.submitted_invocations, w.r.trace, b);
}

/// A run that it can be.
proof fn lemma_some_run(t: SessionTrace) -> (w: Served)
    requires
        release_claim(t),
    ensures
        run_of(t, w),
{
    reveal(release_claim);
    choose|w: Served| #[trigger] run_of(t, w)
}

/// What the claim says of output `i` that was written down: its read, at an entry of a host's log,
/// in the world's own invocations.
proof fn lemma_came(t: SessionTrace, i: int) -> (x: (Served, (DeviceId, int)))
    requires
        release_claim(t),
        0 <= i < t.emitted.len(),
    ensures
        ({
            let (w, at, e) = (x.0, x.1, t.emitted[i]);
            let k = e.invocation as int;
            &&& run_of(t, w) && k < t.submitted_invocations.len() && k <= t.upto
                && t.submitted_invocations[k].steps.contains(e.value.step)
            &&& e.via < t.opened.d.plans[t.submitted_invocations[k].plan as int].exit.len()
            &&& t.opened.d.plans[t.submitted_invocations[k].plan as int].exit[e.via as int] matches MemAssert::Stores {
                view,
                target,
            } && target.node == e.value.node && emission_read_by_host(
                t.opened.d,
                w.r,
                t.world.ran,
                e,
                view,
                at,
            )
        }),
{
    let w = lemma_some_run(t);
    lemma_claimed(t, w);
    let e = t.emitted[i];
    assert(emission_read_back(t.opened.d, w.r, t.world.ran, t.upto, w.r.emitted[i])) by {
        reveal(emissions_read_back);
    }
    reveal(emission_read_back);
    let view = exit_of(t.opened.d, w.r, e.invocation as int)[e.via as int]->Stores_view;
    let at = choose|at: (DeviceId, int)| #[trigger]
        emission_read_by_host(t.opened.d, w.r, t.world.ran, e, view, at);
    (w, at)
}

/// Control: **emitted tokens and nothing done**: an output was written down, and no host ran
/// anything. So also for a server whose logs are all empty.
proof fn control_nothing_ran(t: SessionTrace, i: int)
    requires
        0 <= i < t.emitted.len(),
        t.world.ran == IMap::<(DeviceId, int), HostWorkEntry>::empty() || forall|x: DeviceId|
         #[trigger]
            t.world.logs.contains_key(x) ==> t.world.logs[x].len() == 0,
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        reveal(emission_read_by_host);
        let (w, at) = lemma_came(t, i);
        lemma_claimed(t, w);
    }
}

/// Control: **a token of a step that no invocation lists**, such as a step of the padding stage.
proof fn control_step_of_no_invocation(t: SessionTrace, i: int)
    requires
        0 <= i < t.emitted.len(),
        forall|k: int|
            0 <= k < t.submitted_invocations.len() ==> !(
            #[trigger] t.submitted_invocations[k]).steps.contains(t.emitted[i].value.step),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        let (w, at) = lemma_came(t, i);
        assert(!t.submitted_invocations[t.emitted[i].invocation as int].steps.contains(
            t.emitted[i].value.step,
        ));
    }
}

/// Control: **a token of an invocation whose plan hands nothing of its node to the host**, such as
/// a table update.
proof fn control_plan_hands_nothing(t: SessionTrace, i: int)
    requires
        0 <= i < t.emitted.len(),
        t.emitted[i].invocation < t.submitted_invocations.len(),
        forall|v: int|
            #![trigger t.opened.d.plans[t.submitted_invocations[t.emitted[i].invocation as int].plan as int].exit[v]]
            0 <= v
                < t.opened.d.plans[t.submitted_invocations[t.emitted[i].invocation as int].plan as int].exit.len()
                ==> !(
            t.opened.d.plans[t.submitted_invocations[t.emitted[i].invocation as int].plan as int].exit[v] matches MemAssert::Stores {
                target,
                ..
            } && target.node == t.emitted[i].value.node),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        let (w, at) = lemma_came(t, i);
    }
}

/// Control: **a read that returned, but of another value of the same invocation**: what each host
/// ran under the read's name lies outside every buffer of the exit fact that the output names.
proof fn control_read_of_other_value(t: SessionTrace, i: int)
    requires
        0 <= i < t.emitted.len(),
        ({
            let e = t.emitted[i];
            let st = t.submitted_invocations[e.invocation as int];
            forall|at: (DeviceId, int), c: int|
                #![trigger t.world.ran[at], t.opened.d.plans[st.plan as int].exit[e.via as int]->Stores_view.cells[c]]
                t.world.ran.contains_key(at) && logged(t.world.logs, at.0, at.1, e.read)
                    && t.world.ran[at] is Read && 0 <= c
                    < t.opened.d.plans[st.plan as int].exit[e.via as int]->Stores_view.cells.len()
                    ==> t.world.ran[at]->Read_src.addrs().disjoint(
                    buffer_bytes(
                        st.args,
                        t.opened.d.plans[st.plan as int].frame,
                        t.opened.d.plans[st.plan as int].exit[e.via as int]->Stores_view.cells[c].buffer,
                    ),
                )
        }),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        reveal(emission_read_by_host);
        let (w, at) = lemma_came(t, i);
        lemma_claimed(t, w);
        let e = t.emitted[i];
        let st = t.submitted_invocations[e.invocation as int];
        let view = t.opened.d.plans[st.plan as int].exit[e.via as int]->Stores_view;
        let src = t.world.ran[at]->Read_src;
        let c = choose|c: int|
            0 <= c < view.cells.len() && src.addrs().subset_of(
                buffer_bytes(
                    st.args,
                    t.opened.d.plans[st.plan as int].frame,
                    (#[trigger] view.cells[c]).buffer,
                ),
            );
        assert(src.addrs().contains(Addr { device: src.device, offset: src.base as int }));
        assert(src.addrs().disjoint(
            buffer_bytes(st.args, t.opened.d.plans[st.plan as int].frame, view.cells[c].buffer),
        ));
    }
}

/// Control: **one read for many invocations**: under the output's name a host's log has no entry by
/// itself, such as a replayed graph that lists the reads of a thousand invocations and ran once.
proof fn control_read_by_replay(t: SessionTrace, i: int)
    requires
        0 <= i < t.emitted.len(),
        forall|at: (DeviceId, int)| #[trigger]
            t.world.ran.contains_key(at) && logged(t.world.logs, at.0, at.1, t.emitted[i].read)
                ==> !(t.world.logs[at.0][at.1] is Op),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        reveal(emission_read_by_host);
        let (w, at) = lemma_came(t, i);
        lemma_claimed(t, w);
        assert(t.world.ran.contains_key(at));
    }
}

/// Control: **an item without a place**: at the arguments of the output's invocation no cell of its
/// exit fact has both an address and a width, as when the arguments lack a parameter that the
/// offset names. Then the fact names no byte, and a read of one byte would bring back every item
/// that it counts. `w` is any run that the trace can be.
proof fn control_item_without_place(t: SessionTrace, w: Served, i: int)
    requires
        run_of(t, w),
        0 <= i < t.emitted.len(),
        ({
            let e = t.emitted[i];
            let st = w.r.invocations[e.invocation as int];
            let v = t.opened.d.plans[st.plan as int].exit[e.via as int]->Stores_view;
            forall|pt: Point, c: int|
                0 <= c < v.cells.len() ==> (#[trigger] cell_addr(
                    invocation_exit(st),
                    st.args,
                    pt,
                    v.cells[c],
                )) is None || v.cells[c].dtype.width == 0
        }),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        reveal(emitted_item_counted);
        lemma_claimed(t, w);
        let e = w.r.emitted[i];
        let item = choose|item: spec_fn(int) -> int| #[trigger]
            emission_items_apart(t.opened.d, w.r, item);
        assert(emission_items_apart(t.opened.d, w.r, item)) by {
            reveal(emissions_apart);
        }
        assert(emitted_item_counted(t.opened.d, w.r, e, item(i))) by {
            reveal(emission_items_apart);
        }
        let st = w.r.invocations[e.invocation as int];
        let v = exit_of(t.opened.d, w.r, e.invocation as int)[e.via as int]->Stores_view;
        let pt = choose|pt: Point| #[trigger]
            in_box(st.args, pt, v.rank, v.bounds) && v.cells.len() > 0 && forall|c: int|
                0 <= c < v.cells.len() ==> v.cells[c].dtype.width > 0 && (#[trigger] cell_addr(
                    invocation_exit(st),
                    st.args,
                    pt,
                    v.cells[c],
                )) is Some;
        assert(cell_addr(invocation_exit(st), st.args, pt, v.cells[0]) is Some);
    }
}

/// Control: **two items at one place**: outputs `i` and `j` of one invocation have two items, of
/// one exit fact or each of its own, and a cell of each item covers byte `x`, as when an offset
/// does not depend on the item, or two facts name the same bytes. Then one item that came back
/// would stand for both. `w` is any run that the trace can be.
proof fn control_items_at_one_place(
    t: SessionTrace,
    w: Served,
    i: int,
    j: int,
    p: (Point, int),
    q: (Point, int),
    x: Addr,
)
    requires
        run_of(t, w),
        0 <= i < t.emitted.len() && 0 <= j < t.emitted.len() && t.emitted[i].invocation
            == t.emitted[j].invocation,
        ({
            let (e, e2) = (t.emitted[i], t.emitted[j]);
            let st = w.r.invocations[e.invocation as int];
            let v = t.opened.d.plans[st.plan as int].exit[e.via as int]->Stores_view;
            let v2 = t.opened.d.plans[st.plan as int].exit[e2.via as int]->Stores_view;
            &&& in_box(st.args, p.0, v.rank, v.bounds) && in_box(st.args, q.0, v2.rank, v2.bounds)
                && p.0.len() > 0 && q.0.len() > 0
            &&& p.0[0] != q.0[0] || e.via != e2.via
            &&& 0 <= p.1 < v.cells.len() && 0 <= q.1 < v2.cells.len()
            &&& cell_bytes(invocation_exit(st), st.args, p.0, v.cells[p.1]).contains(x)
                && cell_bytes(invocation_exit(st), st.args, q.0, v2.cells[q.1]).contains(x)
        }),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        lemma_claimed(t, w);
        let (e, e2) = (w.r.emitted[i], w.r.emitted[j]);
        let item = choose|item: spec_fn(int) -> int| #[trigger]
            emission_items_apart(t.opened.d, w.r, item);
        assert(emission_items_apart(t.opened.d, w.r, item)) by {
            reveal(emissions_apart);
        }
        assert(places_apart(t.opened.d, w.r, e, e2)) by {
            reveal(emission_items_apart);
        }
        reveal(places_apart);
        let st = w.r.invocations[e.invocation as int];
        let v = exit_of(t.opened.d, w.r, e.invocation as int)[e.via as int]->Stores_view;
        let v2 = exit_of(t.opened.d, w.r, e.invocation as int)[e2.via as int]->Stores_view;
        assert(cell_bytes(invocation_exit(st), st.args, p.0, v.cells[p.1]).disjoint(
            cell_bytes(invocation_exit(st), st.args, q.0, v2.cells[q.1]),
        ));
    }
}

/// Control: **a read that came back too short**: exit fact `via` names a byte that no host read
/// under the output's name returned, such as that of a second item. `w` is any run that the trace
/// can be.
proof fn control_read_too_short(t: SessionTrace, w: Served, i: int, x: Addr)
    requires
        run_of(t, w),
        0 <= i < t.emitted.len(),
        ({
            let e = t.emitted[i];
            let st = w.r.invocations[e.invocation as int];
            view_footprint(
                invocation_exit(st),
                st.args,
                t.opened.d.plans[st.plan as int].exit[e.via as int]->Stores_view,
            ).contains(x)
        }),
        forall|at: (DeviceId, int)| #[trigger]
            t.world.ran.contains_key(at) && t.world.ran[at] is Read && logged(
                t.world.logs,
                at.0,
                at.1,
                t.emitted[i].read,
            ) ==> !t.world.ran[at]->Read_src.addrs().contains(x),
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        reveal(emission_read_by_host);
        lemma_claimed(t, w);
        let e = w.r.emitted[i];
        assert(emission_read_back(t.opened.d, w.r, t.world.ran, t.upto, e)) by {
            reveal(emissions_read_back);
        }
        reveal(emission_read_back);
        let view = exit_of(t.opened.d, w.r, e.invocation as int)[e.via as int]->Stores_view;
        let at = choose|at: (DeviceId, int)| #[trigger]
            emission_read_by_host(t.opened.d, w.r, t.world.ran, e, view, at);
        assert(t.world.ran.contains_key(at));
    }
}

/// `n + 1` numbers below `n` are not all different.
proof fn lemma_no_room(f: spec_fn(int) -> int, n: nat) -> (p: (int, int))
    requires
        forall|i: int| 0 <= i <= n ==> 0 <= #[trigger] f(i) < n,
    ensures
        0 <= p.0 < p.1 <= n && f(p.0) == f(p.1),
    decreases n,
{
    let last = f(n as int);
    if n == 0 {
        assert(0 <= f(0) < 0);
        (0, 1)
    } else if exists|i: int| 0 <= i < n && #[trigger] f(i) == last {
        (choose|i: int| 0 <= i < n && #[trigger] f(i) == last, n as int)
    } else {
        let top = n - 1;
        let g = |i: int|
            if f(i) == top {
                last
            } else {
                f(i)
            };
        assert forall|i: int| 0 <= i <= top implies 0 <= #[trigger] g(i) < top by {
            assert(f(i) != last);
        }
        let p = lemma_no_room(g, top as nat);
        assert(f(p.0) != last && f(p.1) != last);
        p
    }
}

/// The exit fact of emission `e` counts at most `n` items, at the arguments of its invocation.
spec fn items_at_most(d: Deployment, r: Run, e: Emission, n: nat) -> bool {
    let st = r.invocations[e.invocation as int];
    let v = d.plans[st.plan as int].exit[e.via as int]->Stores_view;
    forall|pt: Point| #[trigger]
        in_box(st.args, pt, v.rank, v.bounds) && pt.len() > 0 ==> 0 <= pt[0] < n
}

/// Control: **more tokens than items**: `n + 1` outputs of different steps are said to come by one
/// exit from one invocation whose exit fact counts at most `n` items at that invocation's
/// arguments. With `n` one: a thousand steps of many requests, all read off one decode. The trace
/// may list all these steps in the invocation.
proof fn control_more_steps_than_items(t: SessionTrace, w: Served, first: int, k: nat, n: nat)
    requires
        run_of(t, w),
        0 <= first && first + n < t.emitted.len(),
        forall|i: int|
            first <= i <= first + n ==> {
                let e = #[trigger] t.emitted[i];
                &&& e.invocation == k && e.via == t.emitted[first].via
                &&& items_at_most(t.opened.d, w.r, e, n)
            },
        forall|i: int, j: int|
            first <= i < j <= first + n ==> (#[trigger] t.emitted[i]).value.step != (
            #[trigger] t.emitted[j]).value.step,
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        reveal(emitted_item_counted);
        lemma_claimed(t, w);
        let item = choose|item: spec_fn(int) -> int| #[trigger]
            emission_items_apart(t.opened.d, w.r, item);
        assert(emission_items_apart(t.opened.d, w.r, item)) by {
            reveal(emissions_apart);
        }
        reveal(emission_items_apart);
        let f = |i: int| item(first + i);
        assert forall|i: int| 0 <= i <= n implies 0 <= #[trigger] f(i) < n by {
            let e = w.r.emitted[first + i];
            assert(t.emitted[first + i] == e);
            assert(emitted_item_counted(t.opened.d, w.r, e, item(first + i)) && items_at_most(
                t.opened.d,
                w.r,
                e,
                n,
            ));
        }
        let p = lemma_no_room(f, n);
        assert(w.r.emitted[first + p.0].value.step == w.r.emitted[first + p.1].value.step);
        assert(t.emitted[first + p.0].value.step != t.emitted[first + p.1].value.step);
    }
}

/// **A right server with two exits**: one invocation gives out two steps, each in item 0 of an exit
/// of its own, and the two items share no byte. Nothing is wrong with it, and the clause holds. A
/// clause that counted the items of both exits as one would refuse it.
proof fn example_two_exits(d: Deployment, r: Run)
    requires
        r.emitted.len() == 2 && r.emitted[0].invocation == r.emitted[1].invocation
            && r.emitted[0].via != r.emitted[1].via,
        r.emitted[0].value.step != r.emitted[1].value.step,
        emitted_item_counted(d, r, r.emitted[0], 0) && emitted_item_counted(d, r, r.emitted[1], 0),
        places_apart(d, r, r.emitted[0], r.emitted[0]) && places_apart(
            d,
            r,
            r.emitted[1],
            r.emitted[1],
        ),
        places_apart(d, r, r.emitted[0], r.emitted[1]) && places_apart(
            d,
            r,
            r.emitted[1],
            r.emitted[0],
        ),
    ensures
        emissions_apart(d, r),
{
    let item = |i: int| 0int;
    assert(emission_items_apart(d, r, item)) by {
        reveal(emission_items_apart);
    }
    reveal(emissions_apart);
}

/// Control: **a call left out**: an invocation whose results were read has a launch that no entry
/// of its GPU's log is. No entry has the event at all, or a replayed graph has it with one node
/// less: the event's other launches and not this one. `w` is any run that the trace can be.
proof fn control_call_left_out(t: SessionTrace, w: Served, e: EventRef, l: int)
    requires
        run_of(t, w),
        is_event(t.opened.d, w.r, e) && e.step <= t.upto && 0 <= l < event_of(
            t.opened.d,
            w.r,
            e,
        ).launches.len(),
        !is_host(t.opened.d.devices, event_of(t.opened.d, w.r, e).launches[l].device),
        forall|n: int| #[trigger]
            logged(t.world.logs, event_of(t.opened.d, w.r, e).launches[l].device, n, e) ==> {
                let s = t.world.logs[event_of(t.opened.d, w.r, e).launches[l].device][n];
                s is Replay && forall|j: int|
                    0 <= j < s->Replay_launches.len() ==> #[trigger] s->Replay_launches[j] != (
                        e,
                        l as nat,
                    )
            },
    ensures
        !release_claim(t),
{
    if release_claim(t) {
        reveal(launch_sent);
        lemma_claimed(t, w);
        reveal(invocations_sent);
        let dev = event_of(t.opened.d, w.r, e).launches[l].device;
        let n = choose|n: int| #[trigger] launch_sent(t.world.logs, dev, n, e, l);
        assert(logged(t.world.logs, dev, n, e)) by {
            reveal(entry_has);
        }
    }
}

} // verus!
