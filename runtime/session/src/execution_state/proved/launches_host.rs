//! **The entries of uploads, readbacks, host units and host reads are their plan's**. `launches`
//! puts them together.
//!
//! What remains to be shown of an entry is its call (`lemma_packed_right`): the words that the
//! plan's launches receive on the entry's device. A copy has them from the plan (`copy_right`), a
//! host unit from its kernel's own contract (`HostKernel::lemma_sent`), and a host read from the
//! listed read (`read_planned`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::launches::{entry_of_item, lemma_item_event, lemma_packed_right, op_right};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::built::{built_item, copy_right};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::planned::{runs_subs, unit_named};
use coral_runtime_execution::session::opened_ok::OpenCtx;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::{lemma_opened_hosts, opened_ok};
use coral_runtime_execution::session::opened_plans::OpenedPlans;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::{lemma_steps_shape, steps_written};
use coral_runtime_runner::host_units::HostWork;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::host_units::{host_units_ok, on_host};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::entries::lemma_launches_on_range;
use coral_runtime_runner::runner::record::kept::{LoggedHostRead, InvocationSubmission};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::reads_planned::{
    lemma_read_planned_run, lemma_read_planned_terms, read_planned,
};
use coral_runtime_runner::runner::record::{Doing, EventWork};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{entry_matches_event, lemma_item_parts, owner_id};
use coral_runtime_runner::runner::sides::Sides;
use coral_runtime_plugin::plugin::backend::DevRange;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{copy_sent, packs};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::read_sent;
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, is_host, launched_on};
use coral_spec::execution::memory::{Args, DeviceId, Mem};
use coral_spec::execution::run::written::SubmittedInvocation;
use coral_spec::execution::run::{Run, Submission};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{event_of, is_event, launches_on, parts};
use vstd::prelude::*;

verus! {

/// The entry of an upload: the copy from the slot that its fill named, with the staged bytes.
pub(super) proof fn lemma_upload_right<'a, B: Backend, K: HostKernel<B>>(
    at: (Deployment, Run, Sides<B>),
    host: (K, Seq<K::Unit>),
    x: InvocationSubmission<'a>,
    i: int,
    s: Submission,
)
    requires
        entry_of_item(at, host, x, i, s),
        x.ws[i].work is Upload,
    ensures
        op_right(at.0, at.1, owner_id(at.2, x.ws[i].owner), s),
{
    let (d, r, sides) = at;
    lemma_item_event(at, host, x, i, s);
    let dev = owner_id(sides, x.ws[i].owner);
    let ls = event_of(d, r, s->Op_at).launches;
    assert forall|m: Mem| #[trigger]
        packs(ls, dev, r.invocations[x.k as int].args, m, s->Op_sent) by {
        reveal(built_item);
        reveal(entry_matches_event);
        let (dst, fill) = (x.ws[i].work->Upload_dst, x.ws[i].work->Upload_fill);
        let slot = x.ws[fill as int].work->Host_dst;
        assert(copy_right::<B>(ls, dev, r.invocations[x.k as int].args, slot, dst));
    }
    lemma_packed_right(d, r, dev, s);
}

/// The entry of a copy that names both of its ranges: a readback into its outbox, a copy into a
/// host cache slot, and one out of it. Only the last stages bytes, and its event is an upload.
pub(super) proof fn lemma_moved_right<'a, B: Backend, K: HostKernel<B>>(
    at: (Deployment, Run, Sides<B>),
    host: (K, Seq<K::Unit>),
    x: InvocationSubmission<'a>,
    i: int,
    s: Submission,
)
    requires
        entry_of_item(at, host, x, i, s),
        x.ws[i].work is Read || x.ws[i].work is Keep || x.ws[i].work is RestoreCopy,
    ensures
        op_right(at.0, at.1, owner_id(at.2, x.ws[i].owner), s),
{
    let (d, r, sides) = at;
    lemma_item_event(at, host, x, i, s);
    let dev = owner_id(sides, x.ws[i].owner);
    let ls = event_of(d, r, s->Op_at).launches;
    let (src, dst) = match x.ws[i].work {
        Doing::Read { src, dst } | Doing::Keep { src, dst } | Doing::RestoreCopy { src, dst } => (
            src,
            dst,
        ),
        _ => arbitrary(),
    };
    assert(s->Op_sent == seq![copy_sent(B::copy_code(), seq![(src, dst)])] && (s->Op_staged is Some
        ==> x.ws[i].work is RestoreCopy)) by {
        reveal(entry_matches_event);
    }
    assert(copy_right::<B>(ls, dev, r.invocations[x.k as int].args, src, dst)) by {
        reveal(built_item);
    }
    assert forall|m: Mem| #[trigger]
        packs(ls, dev, r.invocations[x.k as int].args, m, s->Op_sent) by {}
    lemma_packed_right(d, r, dev, s);
}

/// **A host kernel's call is what its contract's one launch receives**, on the device of that
/// launch, at every memory.
proof fn lemma_kernel_packs<B: Backend, K: HostKernel<B>>(
    k: K,
    u: K::Unit,
    args: Args,
    to: (DevRange, DevRange),
    dev: DeviceId,
    m: Mem,
)
    requires
        k.binds(u, args, to.0, to.1),
        k.contract(u).events.len() == 1 ==> launched_on(k.contract(u).events[0], dev),
    ensures
        k.contract(u).events.len() == 1,
        packs(k.contract(u).events[0].launches, dev, args, m, k.sent(u, to.0, to.1)),
{
    k.lemma_sent(u, args, to.0, to.1, m);
    let ls = k.contract(u).events[0].launches;
    assert(launches_on(ls, dev).len() == 1) by {
        reveal_with_fuel(Seq::filter, 2);
        let s = Seq::new(ls.len(), |i: int| i);
        assert(s.drop_last() =~= Seq::<int>::empty());
        assert(s.last() == 0 && ls[0].device == dev);
    }
    lemma_launches_on_range(ls, dev);
    assert(launches_on(ls, dev)[0] == 0);
    reveal(packs);
}

/// The entry of a host unit. The list does not say that such an entry staged nothing; the host's
/// own log does (`Sides::lemma_logs_kept`).
pub(super) proof fn lemma_host_unit_right<'a, B: Backend, K: HostKernel<B>>(
    at: (Deployment, Run, Sides<B>),
    host: (K, Seq<K::Unit>),
    x: InvocationSubmission<'a>,
    i: int,
    s: Submission,
)
    requires
        entry_of_item(at, host, x, i, s),
        x.ws[i].work is Host,
        s->Op_staged is None,
    ensures
        op_right(at.0, at.1, owner_id(at.2, x.ws[i].owner), s),
{
    let (d, r, sides) = at;
    lemma_item_event(at, host, x, i, s);
    let dev = owner_id(sides, x.ws[i].owner);
    let (e, args) = (s->Op_at, r.invocations[x.k as int].args);
    let (unit, from, dst) = (
        x.ws[i].work->Host_unit,
        x.ws[i].work->Host_from,
        x.ws[i].work->Host_dst,
    );
    let u = host.1[unit as int];
    lemma_item_parts(sides, x.k, x.ws[i]);
    assert(s->Op_sent == host.0.sent(u, from.range(), dst) && host.0.binds(
        u,
        args,
        from.range(),
        dst,
    )) by {
        reveal(entry_matches_event);
    }
    assert(host.0.contract(u) == contract_of(d, r.invocations[x.k as int].plan, e.unit as int)) by {
        reveal(built_item);
    }
    assert(launched_on(event_of(d, r, e), dev)) by {
        assert(parts(d, r, e).contains(dev));
    }
    assert forall|m: Mem| #[trigger]
        packs(event_of(d, r, e).launches, dev, args, m, s->Op_sent) by {
        host.0.lemma_sent(u, args, from.range(), dst, m);
        lemma_kernel_packs::<B, K>(host.0, u, args, (from.range(), dst), dev, m);
    }
    lemma_packed_right(d, r, dev, s);
}

/// **A host unit runs only on a host of the deployment**: the opened plan lists it on that host. So
/// its entry is in a host's log, which stages nothing. `w` is an item of a record of plan `p`, and
/// `dev` a device of its event.
pub(super) proof fn lemma_unit_on_host<B: Backend, K: HostKernel<B>>(
    d: Deployment,
    o: (OpenedPlans<K::Unit>, OpenCtx),
    host: (K, Seq<K::Unit>),
    p: nat,
    w: EventWork,
    dev: DeviceId,
)
    requires
        opened_ok::<B, K>(o.0, o.1, host.0) && o.1.deployment == d,
        p < d.plans.len(),
        unit_named(o.0, host.1, p, w),
        w.work is Host,
        w.local < contract_of(d, p, w.unit as int).events.len(),
        launched_on(contract_of(d, p, w.unit as int).events[w.local as int], dev),
    ensures
        is_host(d.devices, dev),
{
    let (unit, hv, hosts) = (
        w.work->Host_unit,
        o.0.spec_plans()[p as int].spec_host_units(),
        o.0.spec_hosts(),
    );
    lemma_opened_hosts::<B, K>(o.0, o.1, host.0);
    assert(exists|n: int|
        0 <= n < hv.len() && #[trigger] hv[n].has(
            w.unit as int,
            HostWork::Kernel(host.1[unit as int]),
        )) by {
        reveal(unit_named);
    }
    let n = choose|n: int|
        0 <= n < hv.len() && #[trigger] hv[n].has(
            w.unit as int,
            HostWork::Kernel(host.1[unit as int]),
        );
    assert(hv.len() == hosts.len()) by {
        reveal(opened_ok);
        assert(coral_runtime_execution::session::opened_ok::plan_ok::<B, K>(
            o.0.spec_plans()[p as int],
            o.1,
            host.0,
            hosts,
            p as int,
        ));
        reveal(coral_runtime_execution::session::opened_ok::plan_ok);
    }
    assert(on_host(d, p, w.unit as int, o.0.spec_plans()[p as int].spec_host_units()[n].host()))
        by {
        reveal(host_units_ok);
    }
    reveal(on_host);
}

/// The entry of the host read `x`: the one that the record's plan has.
pub(super) proof fn lemma_host_read_right<B: Backend>(
    at: (Deployment, Run, Sides<B>),
    subs: Seq<SubmittedInvocation>,
    x: LoggedHostRead,
    s: Submission,
)
    requires
        steps_written(at.0, at.1) && runs_subs(at.1, subs),
        read_planned(at.0, at.2, subs, x),
        s is Op && s->Op_at == x.at && s->Op_sent == read_sent(x.code) && s->Op_staged is None,
    ensures
        op_right(at.0, at.1, at.2.hosts()[x.j as int].host(), s),
{
    let (d, r, sides) = at;
    let dev = sides.hosts()[x.j as int].host();
    lemma_read_planned_terms(d, sides, subs, x);
    assert(subs.len() == r.invocations.len() && r.invocations[x.at.step as int].plan
        == subs[x.at.step as int].plan) by {
        reveal(runs_subs);
    }
    lemma_read_planned_run(d, sides, subs, x, r);
    lemma_steps_shape(d, r);
    assert(is_event(d, r, x.at)) by {
        let st = r.invocations[x.at.step as int];
        assert(st.units[x.at.unit as int].events.len() == contract_of(
            d,
            st.plan,
            x.at.unit as int,
        ).events.len());
    }
    lemma_packed_right(d, r, dev, s);
}

} // verus!
