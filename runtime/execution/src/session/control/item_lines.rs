//! **What `works_planned` says of one item and of one event**, stated clause by clause for proofs
//! in another crate: the reading half of `lemma_built_item_of` and `lemma_built_of`. The check that
//! a run exists for a session's state reads the calls of the state's records from it.
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_runner::runner::record::kept::InvocationSubmission,
    coral_runtime_runner::runner::record::reads_planned::unit_reads_copied_block,
    coral_runtime_runner::runner::record::{
        entry_matches_event, lemma_device_owner, lemma_host_owner, occurrence, owner_id, Doing,
        EventWork, SlotBytesLeft, LogOwner,
    },
    coral_runtime_runner::runner::sides::Sides,
    coral_plan_ir::data::LaunchData,
    coral_runtime_plugin::plugin::backend::{
        copy_sent, frame_args, packs, Backend, HostKernel, InvocationFrame,
    },
    coral_spec::execution::plan_verifier::{
        contract_of, is_host, launched_on, plan_unit, Deployment,
    },
    coral_spec::execution::kernel_contract::views_write_bytes,
    coral_spec::execution::memory::{DeviceId, Mem},
    coral_spec::execution::run::written::SubmittedInvocation,
    coral_spec::execution::run::{
        event_of, is_upload, parts, peer_is_host, Know, Run, SessionId, Submission,
    },
    crate::session::opened_plans::OpenedPlans,
    super::built::{built, built_item, copy_right, has_item, to_host, writes_all},
    super::planned::{item_copies, kept_by_kind, record_planned, runs_as, works_planned},
};
use vstd::prelude::*;

verus! {

/// **Item `at.1` of record `at.0` is an event of its plan, and its work is what the event's
/// launches say**, in any run `r` that has the record. What a copy does is stated for an arbitrary
/// memory `m`.
pub proof fn lemma_item_lines<'a, B: Backend, K: HostKernel<B>>(
    d: Deployment,
    s: Sides<B>,
    kept: ((K, Seq<K::Unit>), OpenedPlans<K::Unit>),
    l: (Seq<InvocationSubmission<'a>>, Seq<SubmittedInvocation>),
    r: Run,
    at: (int, int),
    m: Mem,
)
    requires
        works_planned(d, s, kept.0, kept.1, l),
        0 <= at.0 < l.0.len() && 0 <= at.1 < l.0[at.0].ws.len(),
        l.0[at.0].k < r.invocations.len() && r.invocations[l.0[at.0].k as int].plan
            == l.1[at.0].plan && r.invocations[l.0[at.0].k as int].args == l.1[at.0].args,
    ensures
        ({
            let (k, ws) = (l.0[at.0].k, l.0[at.0].ws);
            let (w, st, x) = (ws[at.1], r.invocations[k as int], occurrence(k, ws[at.1]));
            let (u, e, dev) = (w.unit as int, event_of(d, r, x), owner_id(s, w.owner));
            &&& u < d.plans[st.plan as int].units.len() && d.contracts.contains_key(
                plan_unit(d, st.plan, u).contract,
            )
            &&& w.local < contract_of(d, st.plan, u).events.len() && parts(d, r, x).contains(dev)
            &&& is_upload(d, r, x) == (w.work is Upload || w.work is RestoreCopy)
            &&& match w.work {
                Doing::Launch(ls) => ls@.map_values(|x: LaunchData| x.den()) == e.launches,
                Doing::Upload { dst, fill } => {
                    &&& fill < ws.len() && ws[fill as int].work is Host
                        && ws[fill as int].work->Host_dst.len() == dst.len()
                    &&& packs(
                        e.launches,
                        dev,
                        st.args,
                        m,
                        seq![
                            copy_sent(B::copy_code(), seq![(ws[fill as int].work->Host_dst, dst)]),
                        ],
                    )
                    &&& views_write_bytes(m, st.args, e.writes) == dst.addrs()
                },
                Doing::Read { src, dst } | Doing::Keep { src, dst } => {
                    &&& src.len() == dst.len()
                    &&& packs(
                        e.launches,
                        dev,
                        st.args,
                        m,
                        seq![copy_sent(B::copy_code(), seq![(src, dst)])],
                    )
                },
                Doing::RestoreCopy { src, dst } => {
                    &&& src.len() == dst.len()
                    &&& packs(
                        e.launches,
                        dev,
                        st.args,
                        m,
                        seq![copy_sent(B::copy_code(), seq![(src, dst)])],
                    )
                    &&& views_write_bytes(m, st.args, e.writes) == dst.addrs()
                },
                Doing::Host { unit, .. } => unit < kept.0.1.len() && kept.0.0.contract(
                    kept.0.1[unit as int],
                ) == contract_of(d, st.plan, u),
            }
        }),
{
    let (k, ws) = (l.0[at.0].k, l.0[at.0].ws);
    reveal(works_planned);
    assert(record_planned(d, s, kept.0, kept.1, k, l.1[at.0], ws));
    reveal(record_planned);
    assert(runs_as(r, k, l.1[at.0]));
    assert(built::<B, K>(d, r, s, kept.0, k, ws));
    reveal(built);
    assert(built_item::<B, K>(d, r, s, kept.0, k, ws, at.1));
    reveal(built_item);
}

/// **An item is a copy between a GPU and a host** (an upload, or a readback, also of a kept slot)
/// exactly if its event's launches are one copy on a GPU whose peer is a host.
pub proof fn lemma_item_copies<'a, B: Backend, K: HostKernel<B>>(
    d: Deployment,
    s: Sides<B>,
    kept: ((K, Seq<K::Unit>), OpenedPlans<K::Unit>),
    l: (Seq<InvocationSubmission<'a>>, Seq<SubmittedInvocation>),
    at: (int, int),
)
    requires
        works_planned(d, s, kept.0, kept.1, l),
        0 <= at.0 < l.0.len() && 0 <= at.1 < l.0[at.0].ws.len(),
    ensures
        ({
            let w = l.0[at.0].ws[at.1];
            let ls = contract_of(d, l.1[at.0].plan, w.unit as int).events[w.local as int].launches;
            (w.work is Upload || w.work is RestoreCopy || to_host(w.work)) == (ls.len() == 1
                && !is_host(d.devices, ls[0].device) && peer_is_host(d, ls[0]))
        }),
        // In a plan that is not one of the copy plans, it is an upload that host code filled or a
        // readback for the host.
        !(kept.1.spec_plans()[l.1[at.0].plan as int].spec_plan_invocation_kind() is Copies) ==> !(
        l.0[at.0].ws[at.1].work is RestoreCopy) && !(l.0[at.0].ws[at.1].work is Keep),
{
    reveal(works_planned);
    assert(record_planned(d, s, kept.0, kept.1, l.0[at.0].k, l.1[at.0], l.0[at.0].ws));
    reveal(record_planned);
    reveal(item_copies);
    reveal(kept_by_kind);
    assert(item_copies(d, l.1[at.0].plan, l.0[at.0].ws[at.1]) && kept_by_kind(
        kept.1,
        l.1[at.0].plan,
        l.0[at.0].ws[at.1],
    ));
}

/// **What a launch item's entry sent**: its launches, packed at the record's arguments, for an
/// arbitrary memory `m`.
pub proof fn lemma_launch_sent<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    rec: (nat, InvocationFrame, Seq<EventWork>),
    i: int,
    who: (SessionId, DeviceId, bool),
    e: (Submission, (Seq<ISet<Know>>, Seq<ISet<Know>>), SlotBytesLeft),
    m: Mem,
)
    requires
        entry_matches_event::<B, K>(k, rec, i, who, e.0, e.1, e.2),
        e.0 is Op && rec.2[i].work is Launch,
    ensures
        e.0->Op_staged is None && packs(
            rec.2[i].work->Launch_0@.map_values(|x: LaunchData| x.den()),
            who.1,
            frame_args(rec.1),
            m,
            e.0->Op_sent,
        ),
{
    reveal(entry_matches_event);
    assert(rec.2[i].work->Launch_0@.map_values(|x: LaunchData| x.den())
        =~= rec.2[i].work->Launch_0@.map_values(|l: LaunchData| l.den()));
}

/// **Event `j` of unit `u` of record `q`'s plan has an item on `row`**, if it launches there,
/// unless it is a host's read of a block that a copy brought (`unit_reads_copied_block`).
pub proof fn lemma_event_item<'a, B: Backend, K: HostKernel<B>>(
    d: Deployment,
    s: Sides<B>,
    kept: ((K, Seq<K::Unit>), OpenedPlans<K::Unit>),
    l: (Seq<InvocationSubmission<'a>>, Seq<SubmittedInvocation>),
    r: Run,
    q: int,
    at: (int, int, LogOwner),
) -> (i: int)
    requires
        works_planned(d, s, kept.0, kept.1, l),
        0 <= q < l.0.len(),
        l.0[q].k < r.invocations.len() && r.invocations[l.0[q].k as int].plan == l.1[q].plan
            && r.invocations[l.0[q].k as int].args == l.1[q].args,
        0 <= at.0 < d.plans[l.1[q].plan as int].units.len() && 0 <= at.1 < contract_of(
            d,
            l.1[q].plan,
            at.0,
        ).events.len(),
        launched_on(contract_of(d, l.1[q].plan, at.0).events[at.1], owner_id(s, at.2)),
        match at.2 {
            LogOwner::Device(x) => x < s.devices().len(),
            LogOwner::Host(x) => x < s.hosts().len() && !unit_reads_copied_block(
                d,
                l.1[q].plan,
                at.0,
                s.hosts()[x as int].host(),
            ),
        },
    ensures
        0 <= i < l.0[q].ws.len() && l.0[q].ws[i].unit == at.0 && l.0[q].ws[i].local == at.1
            && l.0[q].ws[i].owner == at.2,
{
    let (k, ws) = (l.0[q].k, l.0[q].ws);
    reveal(works_planned);
    assert(record_planned(d, s, kept.0, kept.1, k, l.1[q], ws));
    reveal(record_planned);
    assert(runs_as(r, k, l.1[q]));
    assert(built::<B, K>(d, r, s, kept.0, k, ws));
    reveal(built);
    assert(has_item(ws, at.0, at.1, at.2)) by {
        match at.2 {
            LogOwner::Device(x) => {
                lemma_device_owner(s, x);
                assert(launched_on(
                    contract_of(d, l.1[q].plan, at.0).events[at.1],
                    s.devices()[x as int].view().device,
                ));
                assert(has_item(ws, at.0, at.1, LogOwner::Device(x as int as usize)));
            },
            LogOwner::Host(x) => {
                lemma_host_owner(s, x);
                assert(launched_on(
                    contract_of(d, l.1[q].plan, at.0).events[at.1],
                    s.hosts()[x as int].host(),
                ));
                assert(has_item(ws, at.0, at.1, LogOwner::Host(x as int as usize)));
            },
        }
    }
    choose|i: int|
        0 <= i < ws.len() && (#[trigger] ws[i]).unit == at.0 && ws[i].local == at.1 && ws[i].owner
            == at.2
}

} // verus!
