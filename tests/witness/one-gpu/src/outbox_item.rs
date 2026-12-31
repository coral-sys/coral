//! **The item by which a record copies a value out to a host**, of any deployment: a unit of one
//! copy from the one GPU to a host has a readback in the record's list (`lemma_copy_out`), and the
//! copy's call says where buffer `b` of the record starts (`lemma_copy_lands`). Nothing here names
//! the example's deployment, since a proof pays for each constant that its file can reach.
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_execution::session::control::{
        item_lines::{lemma_event_item, lemma_item_copies, lemma_item_lines},
        planned::works_planned,
    },
    coral_runtime_execution::session::path::view::PathView,
    coral_runtime_runner::runner::record::{
        kept::submissions_numbered, lemma_item_parts, listed::listed, Doing, LogOwner,
    },
    coral_runtime_plugin::plugin::backend::{copy_sent, packs, Backend, DevRange, HostKernel},
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
};
use vstd::prelude::*;

verus! {

/// Unit `u` of plan `q` is one copy from GPU `dev` to a host.
pub open spec fn copies_out(d: Deployment, q: nat, u: nat, dev: DeviceId) -> bool {
    let c = contract_of(d, q, u as int);
    &&& q < d.plans.len() && u < d.plans[q as int].units.len() && c.events.len() == 1
        && c.events[0].launches.len() == 1
    &&& c.events[0].launches[0].device == dev && !is_host(d.devices, dev) && peer_is_host(
        d,
        c.events[0].launches[0],
    )
}

/// **Record `k` has an item for such a unit**: a readback, whose call is packed at the record's own
/// arguments, at the memory `m`, which is any.
pub proof fn lemma_copy_out<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    k: nat,
    u: nat,
    m: Mem,
) -> (i: int)
    requires
        listed(p.host, p.sides, p.lists, d) && works_planned(
            d,
            p.sides,
            p.host,
            p.opened.0,
            (p.lists.0, p.lists.2),
        ),
        k < p.lists.0.len() && k < p.lists.2.len() && k < r.invocations.len(),
        r.invocations[k as int].plan == p.lists.2[k as int].plan && r.invocations[k as int].args
            == p.lists.2[k as int].args,
        p.sides.devices().len() == 1 && copies_out(
            d,
            p.lists.2[k as int].plan,
            u,
            p.sides.devices()[0].view().device,
        ),
        !is_upload(d, r, EventRef { step: k, unit: u, local: 0 }),
        !(
        p.opened.0.spec_plans()[p.lists.2[k as int].plan as int].spec_plan_invocation_kind() is Copies),
    ensures
        0 <= i < p.lists.0[k as int].ws.len(),
        p.lists.0[k as int].ws[i].work matches Doing::Read { src, dst } && src.len() == dst.len()
            && packs(
            contract_of(d, p.lists.2[k as int].plan, u as int).events[0].launches,
            p.sides.devices()[0].view().device,
            p.lists.2[k as int].args,
            m,
            seq![copy_sent(B::copy_code(), seq![(src, dst)])],
        ),
{
    let (s, dev) = (p.sides, p.sides.devices()[0].view().device);
    let (recs, _, subs) = p.lists;
    let owner = LogOwner::Device(0);
    let c = contract_of(d, subs[k as int].plan, u as int);
    assert(submissions_numbered(recs)) by {
        reveal(listed);
    }
    assert(recs[k as int].k == k) by {
        reveal(submissions_numbered);
    }
    assert(coral_runtime_runner::runner::record::owner_id(s, owner) == dev) by {
        coral_runtime_runner::runner::record::lemma_device_owner(s, 0);
    }
    assert(launched_on(c.events[0], dev)) by {
        assert(c.events[0].launches[0].device == dev);
    }
    let i = lemma_event_item(
        d,
        s,
        (p.host, p.opened.0),
        (recs, subs),
        r,
        k as int,
        (u as int, 0, owner),
    );
    let w = recs[k as int].ws[i];
    lemma_item_parts(s, k, w);
    lemma_item_copies(d, s, (p.host, p.opened.0), (recs, subs), (k as int, i));
    lemma_item_lines(d, s, (p.host, p.opened.0), (recs, subs), r, (k as int, i), m);
    i
}

/// **The copy puts its bytes at the first byte of buffer `b`**, when its call names that as the
/// place, and they are as many as it says.
pub proof fn lemma_copy_lands(
    ls: Seq<Launch>,
    dev: DeviceId,
    c: Seq<u8>,
    a: Args,
    m: Mem,
    at: (DevRange, DevRange),
    to: (BufferId, Affine),
    n: Affine,
)
    requires
        ls.len() == 1 && ls[0].device == dev && ls[0].slots.len() == 3,
        ls[0].slots[1] == (ArgSlot::Ptr { buffer: to.0, offset: to.1 }) && ls[0].slots[2] == (
        ArgSlot::Scalar { value: n, width: 8 }),
        eval_affine(m, a, Seq::empty(), to.1) == Some(0int),
        packs(ls, dev, a, m, seq![copy_sent(c, seq![at])]),
    ensures
        a.base.contains_key(to.0) && a.base[to.0] == at.1.addr() && eval_affine(
            m,
            a,
            Seq::empty(),
            n,
        ) == Some(at.0.len() as int),
{
    let s = copy_sent(c, seq![at]);
    let all = Seq::new(ls.len(), |i: int| i);
    let f = |i: int| ls[i].device == dev;
    assert(launches_on(ls, dev) =~= seq![0int]) by {
        reveal_with_fuel(Seq::filter, 2);
        assert(all.drop_last() =~= Seq::<int>::empty());
        assert(all.last() == 0 && f(0));
    }
    let w = received(ls[0], a, m);
    assert(s.words == w) by {
        reveal(packs);
        assert(seq![s][0].words == w);
    }
    assert(s.words[1] == SlotWord::Ptr(Some(at.1.addr())) && s.words[2] == SlotWord::Scalar(
        Some(at.0.len() as int),
        8,
    )) by {
        reveal(copy_sent);
    }
    reveal(received);
    assert(w[1] == s.words[1] && w[2] == s.words[2]);
}

} // verus!
