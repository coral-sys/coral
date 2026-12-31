//! **A session's host work has values** (`lemma_host_values_exist`): for its records over any trace
//! there are inner values with which every run of them satisfies `host_values_named`. That clause
//! gives each unit that the host kernel runs one value, the kernel's `body` over the memory from
//! which the unit starts. Such a choice exists for two reasons: a unit of a plan has at most one
//! kernel unit (`lemma_one_host_kernel`), and the memory from which a unit starts does not depend
//! on the values (`lemma_written_events`).
#[cfg(verus_keep_ghost)]
use {
    super::*,
    crate::session::opened_plans::hosts_are,
    crate::session::opened_ok::plan_ok,
    coral_runtime_runner::host_units::{HostUnits, host_units_ok, on_host},
    coral_spec::execution::plan_verifier::contract_of,
    coral_spec::execution::memory::{Args, DeviceId, Mem},
    coral_spec::execution::session::{host_unit_values_match, HostUnitValues},
    coral_spec::execution::run::written::{BodyValues, plans_run, written},
    coral_spec::execution::run::DeviceTrace,
};
#[cfg(verus_keep_ghost)]
use {
    coral_theorems::execution::run::written::bodies::{lemma_written_bodies, lemma_written_events},
    coral_theorems::execution::run::written::lemma_written_shape,
};
use vstd::prelude::*;

verus! {

/// Unit `u` runs as the kernel's unit `x` on one of the hosts of `hosts`, a plan's host
/// units.
#[verifier::opaque]
pub closed spec fn runs_as<U>(hosts: Seq<HostUnits<U>>, u: int, x: U) -> bool {
    exists|i: int| 0 <= i < hosts.len() && #[trigger] hosts[i].has(u, HostWork::Kernel(x))
}

/// **A unit of an opened plan has at most one kernel unit.** On one host, verified startup
/// named it once (`host_units_ok`). A host unit has all its launches on one device, and verified
/// startup lists each host once (`hosts_are`), so no second host has it.
pub(crate) proof fn lemma_one_host_kernel<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
    p: int,
    u: int,
    x: K::Unit,
    y: K::Unit,
)
    requires
        opened_ok::<B, K>(o, c, k),
        0 <= p < o.spec_plans().len(),
        runs_as(o.spec_plans()[p].spec_host_units(), u, x),
        runs_as(o.spec_plans()[p].spec_host_units(), u, y),
    ensures
        x == y,
{
    reveal(runs_as);
    let (hv, hosts) = (o.spec_plans()[p].spec_host_units(), o.spec_hosts());
    let i = choose|i: int| 0 <= i < hv.len() && #[trigger] hv[i].has(u, HostWork::Kernel(x));
    let j = choose|j: int| 0 <= j < hv.len() && #[trigger] hv[j].has(u, HostWork::Kernel(y));
    assert(plan_ok::<B, K>(o.spec_plans()[p], c, k, hosts, p) && hosts_are(c.raw, hosts)) by {
        reveal(opened_ok);
    }
    assert forall|a: int| 0 <= a < hv.len() implies hv.len() == hosts.len() && (
    #[trigger] hv[a]).deployment() == c.deployment && hv[a].plan() == p as nat && hv[a].host()
        == DeviceId(hosts[a] as nat) && host_units_ok::<B, K>(hv[a], k) by {
        reveal(plan_ok);
    }
    assert(on_host(c.deployment, p as nat, u, hv[i].host()) && on_host(
        c.deployment,
        p as nat,
        u,
        hv[j].host(),
    )) by {
        reveal(host_units_ok);
    }
    assert(hv[i].host() == hv[j].host()) by {
        reveal(on_host);
        let e = contract_of(c.deployment, p as nat, u).events[0];
        assert(e.launches.len() > 0);
        assert(e.launches[0].device == hv[i].host() && e.launches[0].device == hv[j].host());
    }
    assert(i == j) by {
        reveal(hosts_are);
        assert(hosts[i] == hosts[j]);
    }
    assert(HostWork::Kernel(x) == HostWork::Kernel(y)) by {
        reveal(host_units_ok);
    }
}

/// The kernel's unit as which unit `u` runs on one of the hosts of `hosts`, if there is one:
/// that of the last such device.
spec fn unit_at<U>(hosts: Seq<HostUnits<U>>, u: int) -> Option<U>
    decreases hosts.len(),
{
    if hosts.len() == 0 {
        None
    } else if hosts.last().kernel_at(u) is Some {
        hosts.last().kernel_at(u)
    } else {
        unit_at(hosts.drop_last(), u)
    }
}

/// `unit_at` finds a unit exactly if there is one, and it is one as which `u` runs.
proof fn lemma_unit_at<U>(hosts: Seq<HostUnits<U>>, u: int)
    ensures
        unit_at(hosts, u) matches Some(x) ==> runs_as(hosts, u, x),
        forall|x: U| #[trigger] runs_as(hosts, u, x) ==> unit_at(hosts, u) is Some,
    decreases hosts.len(),
{
    reveal(runs_as);
    if hosts.len() > 0 {
        let d = hosts.drop_last();
        lemma_unit_at(d, u);
        hosts.last().lemma_kernel_at(u);
        assert(hosts[hosts.len() - 1] == hosts.last());
        assert(forall|i: int| 0 <= i < d.len() ==> #[trigger] hosts[i] == d[i]);
        if let Some(x) = unit_at(d, u) {
            let i = choose|i: int| 0 <= i < d.len() && #[trigger] d[i].has(u, HostWork::Kernel(x));
            assert(hosts[i].has(u, HostWork::Kernel(x)));
        }
        assert forall|x: U| #[trigger] runs_as(hosts, u, x) implies unit_at(hosts, u) is Some by {
            let i = choose|i: int|
                0 <= i < hosts.len() && #[trigger] hosts[i].has(u, HostWork::Kernel(x));
            if i < d.len() {
                assert(d[i].has(u, HostWork::Kernel(x)));
                assert(runs_as(d, u, x));
            }
        }
    }
}

/// **What the host kernel computes for unit `u` of plan `q`**, if it runs it, over the memory from
/// which the unit starts and its arguments. There is at most one such value
/// (`lemma_one_host_kernel`). `None`: the kernel does not run that unit, so nothing here fixes its
/// values.
pub closed spec fn inner_of<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    q: nat,
    u: int,
) -> Option<HostUnitValues> {
    if q < h.opened.0.spec_plans().len() {
        match unit_at(h.opened.0.spec_plans()[q as int].spec_host_units(), u) {
            Some(x) => Some(|m: Mem, a: Args| h.host.0.body(x, h.fixed_at_startup.sem, m, a)),
            None => None,
        }
    } else {
        None
    }
}

/// **The claim's statement about inner values (`host_unit_values_match`) is the session's own
/// (`host_values_named`)**, if the values are those that the session has (`inner_of`).
pub proof fn lemma_inner_named<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    inner: spec_fn(nat, int) -> Option<HostUnitValues>,
    r: Run,
)
    requires
        opened_ok::<B, K>(h.opened.0, h.opened.1, h.host.0),
        forall|q: nat, u: int| #[trigger] inner(q, u) == inner_of(h, q, u),
    ensures
        host_unit_values_match(inner, r) == host_values_named(h, r),
{
    reveal(host_unit_values_match);
    reveal(host_values_named);
    let plans = h.opened.0.spec_plans();
    if host_unit_values_match(inner, r) {
        assert forall|k: int, i: int, u: int, x: K::Unit|
            0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len()
                && r.invocations[k].plan < plans.len() && 0 <= i
                < plans[r.invocations[k].plan as int].spec_host_units().len()
                && #[trigger] plans[r.invocations[k].plan as int].spec_host_units()[i].has(
                u,
                HostWork::Kernel(x),
            ) implies r.invocations[k].units[u].body_values == h.host.0.body(
            x,
            h.fixed_at_startup.sem,
            entry(r.invocations[k].units[u]),
            r.invocations[k].args,
        ) by {
            let p = r.invocations[k].plan;
            let hosts = plans[p as int].spec_host_units();
            assert(runs_as(hosts, u, x)) by {
                reveal(runs_as);
            }
            lemma_unit_at(hosts, u);
            lemma_one_host_kernel::<B, K>(
                h.opened.0,
                h.opened.1,
                h.host.0,
                p as int,
                u,
                x,
                unit_at(hosts, u)->0,
            );
            assert(inner(p, u) == inner_of(h, p, u));
        }
    }
    if host_values_named(h, r) {
        assert forall|k: int, u: int|
            0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() implies (inner(
            r.invocations[k].plan,
            u,
        ) matches Some(f) ==> (#[trigger] r.invocations[k].units[u]).body_values == f(
            entry(r.invocations[k].units[u]),
            r.invocations[k].args,
        )) by {
            let p = r.invocations[k].plan;
            if inner(p, u) is Some {
                let hosts = plans[p as int].spec_host_units();
                let x = unit_at(hosts, u)->0;
                lemma_unit_at(hosts, u);
                reveal(runs_as);
                let i = choose|i: int|
                    0 <= i < hosts.len() && #[trigger] hosts[i].has(u, HostWork::Kernel(x));
                assert(plans[p as int].spec_host_units()[i].has(u, HostWork::Kernel(x)));
            }
        }
    }
}

/// The host units of the plan that record `k` runs.
spec fn hosts_at<'a, B: Backend, K: HostKernel<B>>(h: SessionParts<'a, B, K>, k: int) -> Seq<
    HostUnits<K::Unit>,
> {
    h.opened.0.spec_plans()[h.lists.2[k].plan as int].spec_host_units()
}

/// **There are values that satisfy `host_values_named`**, for any trace `t` of the session's
/// records.
pub proof fn lemma_host_values_exist<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    d: Deployment,
    t: DeviceTrace,
) -> (bodies: BodyValues)
    requires
        opened_ok::<B, K>(h.opened.0, h.opened.1, h.host.0),
        plans_run(d, h.lists.2),
    ensures
        forall|r: Run|
            r.invocations == written(d, h.lists.2, t, bodies) ==> #[trigger] host_values_named(
                h,
                r,
            ),
{
    let l = h.lists.2;
    let other = arbitrary::<BodyValues>();
    let any = written(d, l, t, other);
    // What the host kernel computes for each unit, over the memory from which it starts. A unit
    // that the kernel does not run gets some value that nothing reads.
    let bodies: BodyValues = |k: nat, u: int|
        h.host.0.body(
            choose|x: K::Unit| runs_as(hosts_at(h, k as int), u, x),
            h.fixed_at_startup.sem,
            entry(any[k as int].units[u]),
            l[k as int].args,
        );
    let w = written(d, l, t, bodies);
    lemma_written_shape(d, l, t, bodies);
    lemma_written_shape(d, l, t, other);
    lemma_written_bodies(d, l, t, bodies);
    assert forall|r: Run| r.invocations == w implies #[trigger] host_values_named(h, r) by {
        reveal(host_values_named);
        assert forall|k: int, i: int, u: int, x: K::Unit|
            0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len()
                && r.invocations[k].plan < h.opened.0.spec_plans().len() && 0 <= i
                < h.opened.0.spec_plans()[r.invocations[k].plan as int].spec_host_units().len()
                && #[trigger] h.opened.0.spec_plans()[r.invocations[k].plan as int].spec_host_units()[i].has(
            u, HostWork::Kernel(x)) implies r.invocations[k].units[u].body_values == h.host.0.body(
            x,
            h.fixed_at_startup.sem,
            entry(r.invocations[k].units[u]),
            r.invocations[k].args,
        ) by {
            assert(w[k].plan == l[k].plan && w[k].args == l[k].args);
            assert(runs_as(hosts_at(h, k), u, x)) by {
                reveal(runs_as);
            }
            let y = choose|y: K::Unit| runs_as(hosts_at(h, k), u, y);
            lemma_one_host_kernel::<B, K>(
                h.opened.0,
                h.opened.1,
                h.host.0,
                l[k].plan as int,
                u,
                x,
                y,
            );
            assert(w[k].units[u].body_values == bodies(k as nat, u));
            lemma_written_events(d, l, t, bodies, other, k, u);
            assert(w[k].units[u].events == any[k].units[u].events);
        }
    }
    bodies
}

/// **What `host_values_named` says of one unit**: a unit that host `i` of its plan runs as
/// the kernel's `x` has the kernel's own inner values.
pub proof fn lemma_host_value_at<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
    k: int,
    i: int,
    u: int,
    x: K::Unit,
)
    requires
        host_values_named(h, r),
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len(),
        r.invocations[k].plan < h.opened.0.spec_plans().len(),
        0 <= i < h.opened.0.spec_plans()[r.invocations[k].plan as int].spec_host_units().len(),
        h.opened.0.spec_plans()[r.invocations[k].plan as int].spec_host_units()[i].has(
            u,
            HostWork::Kernel(x),
        ),
    ensures
        r.invocations[k].units[u].body_values == h.host.0.body(
            x,
            h.fixed_at_startup.sem,
            entry(r.invocations[k].units[u]),
            r.invocations[k].args,
        ),
{
    reveal(host_values_named);
}

/// **`host_values_named` reads only the opened plans, the host kernel and the semantics**, so a
/// call that keeps these three preserves it for every run.
pub proof fn lemma_host_values_kept<'a, 'b, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    h2: SessionParts<'b, B, K>,
    r: Run,
)
    requires
        host_values_named(h, r),
        h2.opened.0 == h.opened.0 && h2.host.0 == h.host.0 && h2.fixed_at_startup.sem
            == h.fixed_at_startup.sem,
    ensures
        host_values_named(h2, r),
{
    reveal(host_values_named);
}

} // verus!
