//! **No copy between a page and the host's memory stores into bytes that a step's upload staged**
//! (`copies_off_staged`), and whatever stages bytes on the copy stream copies out of a host cache
//! slot (`copy_stream_uploads_restore`).
//!
//! Each entry of a GPU's log is an item of a listed record. An entry on the copy stream is a copy
//! into a host cache slot or out of one (`lemma_off_step_stream_item`), so its record's plan was
//! opened as one that copies. An entry on the steps' queue that staged bytes is an upload, and its
//! record's plan was not. Both are copies between a GPU and a host, so a byte that either writes on
//! a GPU lies in the home of a buffer that its plan names (`lemma_copied_byte`). Verified startup
//! checked that these homes of the two plans are different (`check_copied_allocation_ranges`), the
//! homes on a GPU never change, and no two share a byte.
//!
//! This needs no order between the two and nothing about what a GPU did. It holds for every record
//! that was submitted, including one that failed halfway.
#[cfg(verus_keep_ghost)]
use {
    super::copy_stream_uploads_restore,
    crate::session::{
        args_given::{ranges_from_open, lemma_device_home_made},
        concurrent_copies::copies_off_staged,
        control::planned::{kept_by_kind, lemma_planned_copies, record_planned, works_planned},
        homes::{
            copied::{
                copied_allocation_ranges_ok, copy_stores, home_of, lemma_copied_byte,
                lemma_upload_byte, to_gpu,
            },
            allocation_bytes, allocation_ranges_ok, one_memory_apart, placed,
        },
        host_writes::records_placed,
        kept_args::memory_of,
        names::plan_takes::copies_plan,
        opened_ok::{lemma_copies_plan, lemma_load_copies_none, opened_ok},
        producer::lemma_holds_run,
        rules::uploads_staged::{
            copies_match_events, copy_matches_event, lemma_log_row, writes_range,
        },
        session_run::{lemma_session_runs, session_runs, SessionParts},
    },
    coral_runtime_staged_copies::log::{
        entry_stores,
        last_stager::{lemma_stored_by, stages},
    },
    coral_runtime_runner::runner::{
        order::{
            parts::{log_on_queues, logs_on_streams, on_queues},
            two_queues::off_step_stream,
        },
        record::{
            entry_matches_event,
            kept::lemma_logged_entry,
            lemma_item_parts,
            listed::{lemma_listed_entries, owners::lemma_listed_number},
            occurrence,
            on_queue::lemma_off_step_stream_item,
            owner_id, Doing, LogOwner,
        },
    },
    coral_plan_ir::{
        bounds::{input_bounds_ok, lemma_bounds_unit},
        data::DeploymentData,
    },
    coral_plan_devices::copy::copies_ok,
    coral_runtime_plugin::plugin::backend::{Backend, HostKernel},
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::views_write_bytes,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::host_static::driver_copy,
    coral_spec::execution::run::*,
    coral_theorems::execution::run::*,
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// **What the session proves for this**: every log entry is what its plan says, every record's
/// arguments fit its plan, and the buffers lie in the homes that verified startup checked.
#[verifier::opaque]
pub open spec fn run_ranges_known<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    d: Deployment,
    r: Run,
) -> bool {
    let raw = h.opened.1.raw;
    &&& input_bounds_ok(raw) && submitted_launches_ok(d, r) && forall|k: int|
        0 <= k < r.invocations.len() ==> args_ok(
            d,
            (#[trigger] r.invocations[k]).plan,
            r.invocations[k].args,
        )
    &&& h.homes.fits(raw) && memory_of(raw, h.placed, h.homes.allocation_ranges_of_plans())
        && records_placed(d, r, h.placed) && ranges_from_open(raw, r, h.placed, h.homes.at_open())
}

/// The item of entry `at.1` of the log of GPU `at.0`, an `Op`, and what it says about the entry,
/// its event and its plan.
proof fn lemma_op_item<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
) -> (qi: (int, int))
    requires
        session_runs(h, pe, d, r) && submitted_launches_ok(d, r),
        r.logs.contains_key(at.0) && !is_host(d.devices, at.0) && 0 <= at.1 < r.logs[at.0].len()
            && r.logs[at.0][at.1] is Op,
    ensures
        ({
            let (l, s) = (h.lists, r.logs[at.0][at.1]);
            let (w, e) = (l.0[qi.0].ws[qi.1], s->Op_at);
            let copies_kept_slot = w.work is Keep || w.work is RestoreCopy;
            &&& 0 <= qi.0 < l.0.len() && 0 <= qi.1 < l.0[qi.0].ws.len() && e == occurrence(
                qi.0 as nat,
                w,
            ) && e.step == qi.0
            &&& off_step_stream(s) ==> copies_kept_slot
            &&& s->Op_staged matches Some(b) ==> (w.work matches Doing::Upload { dst, .. }
                && b.bytes.dom() == dst.addrs()) || (w.work matches Doing::RestoreCopy { dst, .. }
                && b.bytes.dom()
                == dst.addrs())
            // An entry of a copy out of a host cache slot stages the slot's bytes, so an entry that
            // stages none belongs to a copy into one.
            &&& w.work is RestoreCopy ==> s->Op_staged is Some
            &&& copy_matches_event(d, r, e.step, w)
            &&& (
            h.opened.0.spec_plans()[r.invocations[qi.0].plan as int].spec_plan_invocation_kind() is Copies)
                == copies_kept_slot
            &&& is_event(
                d,
                r,
                e,
            )
            // If the copies have a queue of their own, a copy to or from a host cache slot is on
            // it.
            &&& copies_kept_slot && !off_step_stream(s) ==> forall|n: int|
                0 <= n < r.logs[at.0].len() ==> !off_step_stream(#[trigger] r.logs[at.0][n])
        }),
{
    let (l, o, sides) = (h.lists, h.opened.0, h.sides);
    let (dev, n) = at;
    lemma_session_runs(h, pe, d, r);
    lemma_holds_run(&h.sides, &h.steps, d, r);
    lemma_planned_copies(d, r, sides, h.host, o, l);
    lemma_listed_number(h.host, sides, l, d);
    lemma_listed_entries(h.host, sides, l, d);
    let owner = lemma_log_row(sides, r, dev);
    lemma_logged_entry(h.host, sides, l.0, l.1, owner, n);
    let s = r.logs[dev][n];
    let (q, i) = choose|q: int, i: int|
        #![trigger l.0[q].placed[i]]
        0 <= q < l.0.len() && 0 <= i < l.0[q].placed.len() && i < l.0[q].held.len() && i
            < l.0[q].ws.len() && l.0[q].placed[i] == (owner, n as nat) && l.0[q].ws[i].owner
            == owner && entry_matches_event(
            h.host,
            (l.0[q].k, l.0[q].frame, l.0[q].ws),
            i,
            (sides.sid(), owner_id(sides, owner), sides.uses_copy_stream()),
            s,
            l.0[q].held[i],
            l.0[q].left,
        );
    let w = l.0[q].ws[i];
    lemma_item_parts(sides, l.0[q].k, w);
    reveal(entry_matches_event);
    assert(s->Op_at == occurrence(l.0[q].k, w)) by {
        reveal(entry_has);
    }
    lemma_off_step_stream_item(sides.uses_copy_stream(), w.work, s);
    assert(copy_matches_event(d, r, l.0[q].k, w)) by {
        reveal(copies_match_events);
    }
    assert(kept_by_kind(o, l.2[q].plan, w)) by {
        reveal(works_planned);
        let g = (l.0, l.2);
        assert(record_planned(d, sides, h.host, o, g.0[q].k, g.1[q], g.0[q].ws));
        reveal(record_planned);
        assert(g.0[q].ws[i] == w);
    }
    reveal(kept_by_kind);
    if (w.work is Keep || w.work is RestoreCopy) && !off_step_stream(s) {
        // Then the copies have no queue of their own, and nothing is on the copy stream.
        sides.lemma_none_off_step_stream(r);
    }
    if s->Op_staged is Some {
        assert(is_upload(d, r, s->Op_at));
        // So the item is one of these two: no host code stages anything on a GPU.
        assert(w.work is Upload || w.work is RestoreCopy) by {
            reveal(copy_matches_event);
        }
        match w.work {
            Doing::Upload { dst, fill } => {
                assert(s->Op_staged->Some_0.bytes.dom() =~= dst.addrs());
            },
            Doing::RestoreCopy { dst, .. } => {
                assert(s->Op_staged->Some_0.bytes.dom() =~= dst.addrs());
            },
            _ => {},
        }
    }
    (q, i)
}

/// **A byte that a copy between a GPU and a host writes on the GPU lies in a home that its plan's
/// copies write**, one of those made at verified startup. `mx`: a memory at which the event writes
/// the byte, and the byte.
proof fn lemma_byte_home<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
    e: EventRef,
    mx: (Mem, Addr),
) -> (w: (int, int, int, int))
    requires
        session_runs(h, pe, d, r) && run_ranges_known(h, d, r),
        is_event(d, r, e) && event_of(d, r, e).launches.len() > 0 && event_of(
            d,
            r,
            e,
        ).launches[0].peer is Some,
        views_write_bytes(
            mx.0,
            r.invocations[e.step as int].args,
            event_of(d, r, e).writes,
        ).contains(mx.1),
        is_upload(d, r, e) || !is_host(d.devices, mx.1.device),
    ensures
        ({
            let (raw, made, q) = (
                h.opened.1.raw,
                h.homes.at_open(),
                r.invocations[e.step as int].plan as int,
            );
            let i = home_of(raw, h.homes.allocation_ranges_of_plans(), q, w) as int;
            &&& !is_host(d.devices, mx.1.device) && 0 <= q < raw.plans@.len()
            &&& to_gpu(raw, q, w) && 0 <= i < made.len() && allocation_bytes(made[i]).contains(mx.1)
        }),
{
    let (raw, p, k) = (h.opened.1.raw, h.placed, e.step as int);
    let (ats, made, st) = (
        h.homes.allocation_ranges_of_plans(),
        h.homes.at_open(),
        r.invocations[k],
    );
    let q = st.plan as int;
    lemma_session_runs(h, pe, d, r);
    reveal(run_ranges_known);
    assert(copies_ok(raw)) by {
        reveal(opened_ok);
    }
    assert(raw.plans@.len() == d.plans.len() && raw.plans@[q].units@.len()
        == d.plans[q].units.len()) by {
        reveal(DeploymentData::den);
        reveal(coral_plan_ir::data::PlanData::den);
    }
    lemma_bounds_unit(raw, q, e.unit as int);
    h.homes.lemma_copied(raw);
    let hs = (p.invocation_homes)(k);
    assert(placed(raw.plans@[q].frame, hs, ats@[q], st.args) && allocation_ranges_ok(
        raw.plans@[q].frame,
        hs,
        ats@[q],
    )) by {
        reveal(records_placed);
        reveal(memory_of);
        assert(p.frames[q] == raw.plans@[q].frame);
    }
    let at = (e.unit as int, e.local as int);
    assert(event_of(d, r, e) == contract_of(d, q as nat, at.0).events[at.1]);
    assert(copy_stores(raw, ats, hs, q, st.args, at, mx)) by {
        reveal(copy_stores);
    }
    if is_upload(d, r, e) {
        reveal(is_upload);
        lemma_upload_byte(raw, ats, hs, q, st.args, at, mx);
    }
    let w = lemma_copied_byte(raw, ats, hs, q, st.args, at, mx);
    lemma_device_home_made(raw, r, p, made, k, home_of(raw, ats, q, w) as int);
    w
}

/// A byte that the entry of a copy staged, or may store to, is one that its event writes at some
/// memory.
proof fn lemma_written_there<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    x: Addr,
) -> (m: Mem)
    requires
        session_runs(h, pe, d, r) && submitted_launches_ok(d, r),
        r.logs.contains_key(at.0) && !is_host(d.devices, at.0) && 0 <= at.1 < r.logs[at.0].len()
            && r.logs[at.0][at.1] is Op,
        entry_stores(d, r, r.logs[at.0][at.1]).contains(x) || stages(r.logs[at.0][at.1], x),
    ensures
        ({
            let e = r.logs[at.0][at.1]->Op_at;
            views_write_bytes(
                m,
                r.invocations[e.step as int].args,
                event_of(d, r, e).writes,
            ).contains(x)
        }),
{
    let s = r.logs[at.0][at.1];
    if stages(s, x) {
        let qi = lemma_op_item(h, pe, d, r, at);
        let w = h.lists.0[qi.0].ws[qi.1];
        let e = s->Op_at;
        let m: Mem = arbitrary();
        let dst = if w.work is Upload {
            w.work->Upload_dst
        } else {
            w.work->RestoreCopy_dst
        };
        assert(dst.addrs().contains(x));
        assert(writes_range(d, r, e, dst)) by {
            reveal(copy_matches_event);
        }
        reveal(writes_range);
        assert(views_write_bytes(m, r.invocations[e.step as int].args, event_of(d, r, e).writes)
            == dst.addrs());
        m
    } else {
        let (e, m) = lemma_stored_by(d, r, s, x);
        assert(e == s->Op_at) by {
            reveal(entry_has);
        }
        m
    }
}

/// **Where a byte lies that an entry stages, or that an entry on the copy stream stores on a GPU**:
/// in a home that the copies of its plan write. An entry on the copy stream belongs to a plan that
/// copies. If a plan that copies has an entry on the steps' queue, nothing is on that GPU's copy
/// stream.
proof fn lemma_entry_home<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    x: Addr,
) -> (w: (int, int, int, int))
    requires
        session_runs(h, pe, d, r) && run_ranges_known(h, d, r),
        r.logs.contains_key(at.0) && !is_host(d.devices, at.0) && 0 <= at.1 < r.logs[at.0].len()
            && r.logs[at.0][at.1] is Op,
        stages(r.logs[at.0][at.1], x) || off_step_stream(r.logs[at.0][at.1]) && entry_stores(
            d,
            r,
            r.logs[at.0][at.1],
        ).contains(x) && !is_host(d.devices, x.device),
    ensures
        ({
            let (raw, made, s) = (h.opened.1.raw, h.homes.at_open(), r.logs[at.0][at.1]);
            let q = r.invocations[s->Op_at.step as int].plan as int;
            let i = home_of(raw, h.homes.allocation_ranges_of_plans(), q, w) as int;
            &&& !is_host(d.devices, x.device) && 0 <= q < raw.plans@.len()
            &&& to_gpu(raw, q, w) && 0 <= i < made.len() && allocation_bytes(made[i]).contains(x)
            &&& off_step_stream(s) ==> copies_plan(raw, q)
            &&& copies_plan(raw, q) && !off_step_stream(s) ==> forall|n: int|
                0 <= n < r.logs[at.0].len() ==> !off_step_stream(#[trigger] r.logs[at.0][n])
        }),
{
    let (s, e) = (r.logs[at.0][at.1], r.logs[at.0][at.1]->Op_at);
    lemma_session_runs(h, pe, d, r);
    assert(submitted_launches_ok(d, r)) by {
        reveal(run_ranges_known);
    }
    let qi = lemma_op_item(h, pe, d, r, at);
    let m = lemma_written_there(h, pe, d, r, at, x);
    assert(event_of(d, r, e).launches.len() == 1 && event_of(d, r, e).launches[0].peer is Some && (
    s->Op_staged is Some ==> is_upload(d, r, e))) by {
        if s->Op_staged is Some {
            assert(is_upload(d, r, e));
            reveal(is_upload);
        } else {
            assert(h.lists.0[qi.0].ws[qi.1].work is Keep);
            reveal(copy_matches_event);
            assert(driver_copy(d, event_of(d, r, e)));
        }
    }
    let w = lemma_byte_home(h, pe, d, r, e, (m, x));
    lemma_copies_plan::<B, K>(
        h.opened.0,
        h.opened.1,
        h.host.0,
        r.invocations[e.step as int].plan as int,
    );
    lemma_load_copies_none::<B, K>(h.opened.0, h.opened.1, h.host.0);
    w
}

/// **A copy on the copy stream and an upload on the steps' queue write no byte in common.** `at`:
/// the GPU, the copy's entry and the upload's entry.
proof fn lemma_two_apart<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
    at: (DeviceId, int, int),
    x: Addr,
)
    requires
        session_runs(h, pe, d, r) && run_ranges_known(h, d, r),
        r.logs.contains_key(at.0) && !is_host(d.devices, at.0) && 0 <= at.1 < r.logs[at.0].len()
            && 0 <= at.2 < r.logs[at.0].len(),
        off_step_stream(r.logs[at.0][at.1]) && !off_step_stream(r.logs[at.0][at.2]) && stages(
            r.logs[at.0][at.2],
            x,
        ),
        entry_stores(d, r, r.logs[at.0][at.1]).contains(x) || stages(r.logs[at.0][at.1], x),
    ensures
        false,
{
    let (g, n1, n2) = at;
    let (s1, s2) = (r.logs[g][n1], r.logs[g][n2]);
    let raw = h.opened.1.raw;
    assert(s1 is Op) by {
        lemma_session_runs(h, pe, d, r);
        lemma_holds_run(&h.sides, &h.steps, d, r);
        reveal(logs_on_streams);
        reveal(log_on_queues);
        assert(on_queues(r.logs[g][n1], true));
    }
    // The upload first, since its byte is on a GPU.
    let a2 = lemma_entry_home(h, pe, d, r, (g, n2), x);
    let a1 = lemma_entry_home(h, pe, d, r, (g, n1), x);
    // One of the two plans copies, and the other does not.
    let (q1, q2) = (
        r.invocations[s1->Op_at.step as int].plan as int,
        r.invocations[s2->Op_at.step as int].plan as int,
    );
    assert(copies_plan(raw, q1) && !copies_plan(raw, q2));
    let (ats, made) = (h.homes.allocation_ranges_of_plans(), h.homes.at_open());
    assert(copied_allocation_ranges_ok(raw, ats) && one_memory_apart(made)) by {
        reveal(run_ranges_known);
        h.homes.lemma_copied(raw);
    }
    let (h1, h2) = (home_of(raw, ats, q1, a1) as int, home_of(raw, ats, q2, a2) as int);
    assert(h1 != h2) by {
        reveal(copied_allocation_ranges_ok);
        assert(to_gpu(raw, q1, a1) && to_gpu(raw, q2, a2));
    }
    assert(allocation_bytes(made[h1]).disjoint(allocation_bytes(made[h2]))) by {
        reveal(one_memory_apart);
    }
}

/// **`copies_off_staged` and `copy_stream_uploads_restore` hold in the session's run.**
pub proof fn lemma_off_staged<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
)
    requires
        session_runs(h, pe, d, r) && run_ranges_known(h, d, r),
    ensures
        copies_off_staged(d, r) && copy_stream_uploads_restore(d, r),
{
    assert(submitted_launches_ok(d, r)) by {
        reveal(run_ranges_known);
    }
    assert(copies_off_staged(d, r)) by {
        reveal(copies_off_staged);
        assert forall|dev: DeviceId, n: int, n2: int, x: Addr|
            r.logs.contains_key(dev) && !is_host(d.devices, dev) && 0 <= n < r.logs[dev].len() && 0
                <= n2 < r.logs[dev].len() && off_step_stream(#[trigger] r.logs[dev][n]) && (
            #[trigger] r.logs[dev][n2]) is Op && !off_step_stream(r.logs[dev][n2])
                && r.logs[dev][n2]->Op_staged is Some
                && r.logs[dev][n2]->Op_staged->Some_0.bytes.contains_key(
                x,
            ) implies !#[trigger] entry_stores(d, r, r.logs[dev][n]).contains(x) && (
        r.logs[dev][n]->Op_staged is Some ==> !r.logs[dev][n]->Op_staged->Some_0.bytes.contains_key(
            x,
        )) by {
            let s = r.logs[dev][n];
            lemma_session_runs(h, pe, d, r);
            lemma_holds_run(&h.sides, &h.steps, d, r);
            assert(s is Op) by {
                reveal(logs_on_streams);
                reveal(log_on_queues);
                assert(on_queues(r.logs[dev][n], true));
            }
            if entry_stores(d, r, s).contains(x) || stages(s, x) {
                lemma_two_apart(h, pe, d, r, (dev, n, n2), x);
            }
        }
    }
    reveal(copy_stream_uploads_restore);
    assert forall|dev: DeviceId, n: int|
        r.logs.contains_key(dev) && !is_host(d.devices, dev) && 0 <= n < r.logs[dev].len()
            && off_step_stream(#[trigger] r.logs[dev][n]) && r.logs[dev][n] is Op
            && r.logs[dev][n]->Op_staged is Some implies {
        let e = r.logs[dev][n]->Op_at;
        !crate::session::rules::uploads_staged::no_kept_source(
            d,
            r.invocations[e.step as int].plan,
            e.unit as int,
            e.local as int,
        )
    } by {
        let qi = lemma_op_item(h, pe, d, r, (dev, n));
        reveal(copy_matches_event);
    }
}

} // verus!
