//! **An occurrence in a log is one launch** (`lemma_logged_lone`): of a host's log by the plans'
//! own check of host units, of the device's log since its story has one call for each entry.
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::{
    history::one_queue,
    noted::{log_tells, ops_before},
    told::ToldDevice,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{
    host::host_entries_own,
    kernel_contract::*,
    memory::DeviceId,
    plan_verifier::*,
    run::{host_static::host_units_launch_once, *},
    session::{calls_ok, entry_planned},
};
#[cfg(verus_keep_ghost)]
use crate::made::logged_events_lone;
use vstd::prelude::*;

verus! {

/// If all launches are on one device, `launches_on` lists all of them.
proof fn lemma_all_on(ls: Seq<Launch>, dev: DeviceId)
    requires
        forall|l: int| 0 <= l < ls.len() ==> (#[trigger] ls[l]).device == dev,
    ensures
        launches_on(ls, dev).len() == ls.len(),
{
    let all = Seq::new(ls.len(), |i: int| i);
    lemma_filter_keeps(all, |i: int| ls[i].device == dev);
}

/// A filter that every element passes changes nothing.
proof fn lemma_filter_keeps(s: Seq<int>, keep: spec_fn(int) -> bool)
    requires
        forall|i: int| 0 <= i < s.len() ==> keep(#[trigger] s[i]),
    ensures
        s.filter(keep) == s,
    decreases s.len(),
{
    reveal(Seq::filter);
    if s.len() > 0 {
        let front = s.drop_last();
        assert forall|i: int| 0 <= i < front.len() implies keep(#[trigger] front[i]) by {
            assert(front[i] == s[i]);
        }
        lemma_filter_keeps(front, keep);
        assert(keep(s[s.len() - 1]));
        assert(front.push(s.last()) =~= s);
    }
}

/// An event with a launch on a host has that one launch: its unit is the host's own.
proof fn lemma_host_lone(d: Deployment, r: Run, e: EventRef, x: DeviceId)
    requires
        host_units_launch_once(d),
        is_event(d, r, e),
        is_host(d.devices, x),
        parts(d, r, e).contains(x),
    ensures
        event_of(d, r, e).launches.len() == 1,
{
    let (q, u, j) = (r.invocations[e.step as int].plan, e.unit as int, e.local as int);
    let ev = event_of(d, r, e);
    assert(contract_of(d, q, u).events[j] == ev);
    let l = choose|l: int| 0 <= l < ev.launches.len() && (#[trigger] ev.launches[l]).device == x;
    assert(is_host(d.devices, contract_of(d, q, u).events[j].launches[l].device));
    assert(unit_host_built(d, q, u));
    assert(plan_event(d, q, u, j));
    reveal(host_units_launch_once);
}

/// An entry of the device that its story tells is one call, so its event is one launch.
proof fn lemma_device_lone(d: Deployment, t: ToldDevice, r: Run, n: int, e: EventRef)
    requires
        host_units_launch_once(d),
        calls_ok(d, r),
        submitted_launches_ok(d, r),
        one_queue(d, r, t.dev),
        r.logs.contains_key(t.dev) && log_tells(t, r.logs[t.dev]),
        logged(r.logs, t.dev, n, e),
        ops_before(r.logs[t.dev], n) < t.story.entries.len(),
    ensures
        is_event(d, r, e) && event_of(d, r, e).launches.len() == 1 && event_of(
            d,
            r,
            e,
        ).launches[0].device == t.dev,
{
    let (dev, log) = (t.dev, r.logs[t.dev]);
    let ls = event_of(d, r, e).launches;
    assert(log[n] matches Submission::Op { at, sent, .. } && at == e && sent.len() == 1) by {
        reveal(log_tells);
        reveal(entry_has);
    }
    assert(is_event(d, r, e) && parts(d, r, e).contains(dev));
    assert(!is_host(d.devices, dev)) by {
        reveal(one_queue);
    }
    if exists|l: int| 0 <= l < ls.len() && is_host(d.devices, (#[trigger] ls[l]).device) {
        let l = choose|l: int| 0 <= l < ls.len() && is_host(d.devices, (#[trigger] ls[l]).device);
        assert(parts(d, r, e).contains(ls[l].device));
        lemma_host_lone(d, r, e, ls[l].device);
    } else {
        assert forall|l: int| 0 <= l < ls.len() implies (#[trigger] ls[l]).device == dev by {
            assert(parts(d, r, e).contains(ls[l].device));
            reveal(one_queue);
        }
        lemma_all_on(ls, dev);
        assert(entry_planned(d, r, dev, log[n])) by {
            reveal(calls_ok);
        }
        reveal(entry_planned);
    }
    let l = choose|l: int| 0 <= l < ls.len() && (#[trigger] ls[l]).device == dev;
    assert(l == 0);
}

/// **An occurrence in a log is one launch on that log's device** (`logged_events_lone`).
pub proof fn lemma_logged_lone(d: Deployment, t: ToldDevice, r: Run)
    requires
        host_units_launch_once(d),
        calls_ok(d, r),
        submitted_launches_ok(d, r),
        host_entries_own(d, r),
        one_queue(d, r, t.dev),
        r.logs.contains_key(t.dev) && log_tells(t, r.logs[t.dev]),
    ensures
        logged_events_lone(d, t, r),
{
    reveal(logged_events_lone);
    assert forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(r.logs, x, n, e) && (x == t.dev ==> ops_before(r.logs[x], n)
            < t.story.entries.len()) implies is_event(d, r, e) && event_of(d, r, e).launches.len()
        == 1 && event_of(d, r, e).launches[0].device == x by {
        if x == t.dev {
            lemma_device_lone(d, t, r, n, e);
        } else {
            assert(is_host(d.devices, x)) by {
                reveal(one_queue);
            }
            reveal(host_entries_own);
            assert(parts(d, r, e).contains(x));
            lemma_host_lone(d, r, e, x);
            let ls = event_of(d, r, e).launches;
            let l = choose|l: int| 0 <= l < ls.len() && (#[trigger] ls[l]).device == x;
            assert(l == 0);
        }
    }
}

} // verus!
