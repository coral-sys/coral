//! **A restore reads the slot that an offload filled** (`restored_from_slot`), in the path's own
//! terms: about its list of records, not about a run. The call that submits a restore establishes
//! it for the new record, for each host cache buffer. It stays true while the list grows
//! (`lemma_restored_from_slot_stays`). For every run of the path it implies that both records used
//! one slot and that nothing stored into it between them (`lemma_restored_from_slot_kept`), on
//! which the source of an offloaded value rests.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use {
    self::whole::lemma_slot_whole,
    self::writers::{
        lemma_logged_writer, lemma_one_slot, lemma_record, lemma_slot_on_host, lemma_write_bytes,
        lemma_writer_logged, written_slot,
    },
    crate::session::path::calls::path_later,
    crate::session::path::groups::{lemma_path, lemma_state, path_holds, path_state},
    crate::session::path::view::PathView,
    crate::session::rules::kept_waits::{
        entry_at, event_at, restored_slot_users_write, restored_slots_whole, users_write,
    },
    crate::session::session_run::lemma_records_are,
    coral_runtime_runner::runner::record::kept::InvocationSubmission,
    coral_runtime_runner::runner::record::last_use::kept_last::{
        lemma_kept_uses, lemma_work_of_is,
    },
    coral_runtime_runner::runner::record::last_use::{
        lemma_item_uses, lemma_use_item, lemma_use_some, log_owner_of, slot_uses_knew_earlier,
        uses, listed_action,
    },
    coral_runtime_runner::runner::record::listed::owners::lemma_listed_number,
    coral_runtime_runner::runner::record::listed::{all_but_last_placed, listed},
    coral_runtime_runner::runner::record::{lemma_item_parts, owner_id, Doing},
    coral_runtime_plugin::plugin::backend::{Backend, HostKernel},
    coral_theorems::execution::run::invocation_physical,
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::{event_ok, ints_hold},
    coral_spec::execution::memory::{byte_range, Addr, BufferId, DeviceId},
    coral_spec::execution::run::*,
};
use vstd::prelude::*;

mod whole;
mod writers;

#[cfg(verus_keep_ghost)]
pub use whole::lemma_home_entry;

verus! {

/// Item `u` of the list is a copy from a GPU into the host cache slot whose bytes are `at`.
// verus-lint: allow(no-new-open-spec): one use of a slot and its kind, a trigger of restored_from_slot
pub open spec fn fills_slot(
    recs: Seq<InvocationSubmission>,
    at: ISet<Addr>,
    u: (int, int),
) -> bool {
    &&& 0 <= u.0 < recs.len() && 0 <= u.1 < recs[u.0].placed.len() && u.1 < recs[u.0].ws.len()
    &&& recs[u.0].ws[u.1].work matches Doing::Keep { dst, .. } && dst.addrs() == at
}

/// Item `u` of the list is a copy from that slot to a GPU.
// verus-lint: allow(no-new-open-spec): the other kind of use
pub open spec fn sends_slot(
    recs: Seq<InvocationSubmission>,
    at: ISet<Addr>,
    u: (int, int),
) -> bool {
    &&& 0 <= u.0 < recs.len() && 0 <= u.1 < recs[u.0].placed.len() && u.1 < recs[u.0].ws.len()
    &&& recs[u.0].ws[u.1].work matches Doing::RestoreCopy { src, .. } && src.addrs() == at
}

/// **Record `jk.1` restores what record `jk.0` offloaded**: its host cache buffer `ae.0` lies where
/// the host cache buffer `ae.1` of record `jk.0` lay, `n` bytes long. A copy of `jk.0` filled that
/// slot, a copy of `jk.1` reads it, and no copy of a record between the two filled it again.
#[verifier::opaque]
pub open spec fn restored_from_slot<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    jk: (int, int),
    ae: (BufferId, BufferId),
    n: nat,
) -> bool {
    let (j, k) = jk;
    let (x, y) = (p.lists.2[j].args, p.lists.2[k].args);
    let at = byte_range(y.base[ae.0], n);
    &&& 0 <= j < k < p.lists.2.len() && k < p.lists.0.len() && 0 < n
    &&& y.base.contains_key(ae.0) && x.base.contains_key(ae.1) && y.base[ae.0] == x.base[ae.1]
    &&& exists|i: int| #[trigger] fills_slot(p.lists.0, at, (j, i))
    &&& exists|i: int| #[trigger] sends_slot(p.lists.0, at, (k, i))
    &&& forall|q: int, i: int| j < q < k ==> !(#[trigger] fills_slot(p.lists.0, at, (q, i)))
}

/// **`restored_from_slot` stays true**: no call changes an entry of the lists.
pub proof fn lemma_restored_from_slot_stays<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    jk: (int, int),
    ae: (BufferId, BufferId),
    n: nat,
)
    requires
        restored_from_slot(p0, jk, ae, n),
        path_later(p0, p1),
    ensures
        restored_from_slot(p1, jk, ae, n),
{
    let (j, k) = jk;
    let at = byte_range(p0.lists.2[k].args.base[ae.0], n);
    reveal(path_later);
    reveal(restored_from_slot);
    let (r0, r1) = (p0.lists.0, p1.lists.0);
    assert(p1.lists.2[j] == p0.lists.2[j] && p1.lists.2[k] == p0.lists.2[k]);
    let i = choose|i: int| #[trigger] fills_slot(r0, at, (j, i));
    assert(r1[j] == r0[j] && fills_slot(r1, at, (j, i)));
    let i = choose|i: int| #[trigger] sends_slot(r0, at, (k, i));
    assert(r1[k] == r0[k] && sends_slot(r1, at, (k, i)));
    assert forall|q: int, i: int| j < q < k implies !(#[trigger] fills_slot(r1, at, (q, i))) by {
        assert(r1[q] == r0[q] && !fills_slot(r0, at, (q, i)));
    }
}

/// **Both records use one slot, and nothing stored into it between them**, in every run of the path
/// in which the records between the two did what their contracts allow. The bytes are those of a
/// slot of the path. Each record between has its host memory elsewhere, or reads this slot and does
/// not fill it.
pub proof fn lemma_restored_from_slot_kept<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    jk: (int, int),
    ae: (BufferId, BufferId),
    n: nat,
)
    requires
        path_holds(p, d, r),
        restored_from_slot(p, jk, ae, n),
        forall|q: int| jk.0 < q < jk.1 ==> invocation_physical(d, #[trigger] r.invocations[q]),
    ensures
        r.invocations[jk.1].args.base.contains_key(ae.0)
            && r.invocations[jk.0].args.base.contains_key(ae.1),
        r.invocations[jk.1].args.base[ae.0] == r.invocations[jk.0].args.base[ae.1],
        protected(r, jk.0, jk.1, byte_range(r.invocations[jk.1].args.base[ae.0], n)),
{
    lemma_path(p, d, r);
    lemma_records_are(p.lists.2, r);
    assert(p.lists.2[jk.0].args == r.invocations[jk.0].args && p.lists.2[jk.1].args
        == r.invocations[jk.1].args) by {
        reveal(restored_from_slot);
    }
    let at = byte_range(r.invocations[jk.1].args.base[ae.0], n);
    reveal(restored_from_slot);
    assert forall|q: int, u: int, e: int|
        #![trigger r.invocations[q].units[u].events[e]]
        jk.0 < q < jk.1 && 0 <= u < r.invocations[q].units.len() && 0 <= e
            < r.invocations[q].units[u].events.len() implies r.invocations[q].units[u].events[e].stores.disjoint(
    at) by {
        assert forall|z: Addr|
            !(#[trigger] r.invocations[q].units[u].events[e].stores.contains(z) && at.contains(
                z,
            )) by {
            if r.invocations[q].units[u].events[e].stores.contains(z) && at.contains(z) {
                lemma_no_store(p, d, r, (jk, ae, n), (q, u, e), z);
            }
        }
    }
}

/// **No event of a record between the two stored byte `z` of the slot.** An event stores only what
/// its contract says that it writes, so this one would be a copy into the slot, and there is none.
/// `c`: the arguments of `restored_from_slot`. `ev`: the record, the unit and the event.
proof fn lemma_no_store<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    c: ((int, int), (BufferId, BufferId), nat),
    ev: (int, int, int),
    z: Addr,
)
    requires
        path_holds(p, d, r),
        restored_from_slot(p, c.0, c.1, c.2),
        c.0.0 < ev.0 < c.0.1 && invocation_physical(d, r.invocations[ev.0]),
        0 <= ev.1 < r.invocations[ev.0].units.len() && 0 <= ev.2
            < r.invocations[ev.0].units[ev.1].events.len(),
        byte_range(p.lists.2[c.0.1].args.base[c.1.0], c.2).contains(z),
    ensures
        !r.invocations[ev.0].units[ev.1].events[ev.2].stores.contains(z),
{
    let (recs, (jk, ae, n)) = (p.lists.0, c);
    let e = EventRef { step: ev.0 as nat, unit: ev.1 as nat, local: ev.2 as nat };
    let at = byte_range(p.lists.2[jk.1].args.base[ae.0], n);
    if r.invocations[ev.0].units[ev.1].events[ev.2].stores.contains(z) {
        assert(0 <= jk.0 && jk.1 < recs.len() && (exists|i: int| #[trigger]
            sends_slot(recs, at, (jk.1, i))) && forall|i: int|
            !(#[trigger] fills_slot(recs, at, (ev.0, i)))) by {
            reveal(restored_from_slot);
        }
        let i = choose|i: int| #[trigger] sends_slot(recs, at, (jk.1, i));
        let k = (jk.1, i);
        lemma_path(p, d, r);
        lemma_state(p, d);
        lemma_item_uses(recs, k);
        lemma_work_of_is(recs, k);
        assert(uses(recs, at, k) && listed_action(recs, k) is RestoreCopy && at.contains(z));
        lemma_slot_on_host(p, d, at, k, z);
        lemma_record(p, d, r, ev.0);
        lemma_stored_writes(d, r, e, z);
        lemma_earlier_record_submitted_whole(p, d, ev.0);
        let (x, m) = lemma_writer_logged(p, d, r, e, z);
        let u = lemma_logged_writer(p, d, r, (x, m, e), z);
        lemma_fill_of(p, d, r, at, k, u, z);
        assert(recs[u.0].k == u.0) by {
            lemma_listed_number(p.host, p.sides, p.lists, d);
        }
        lemma_item_parts(p.sides, recs[u.0].k, recs[u.0].ws[u.1]);
        assert(fills_slot(recs, at, (ev.0, u.1)));
    }
}

/// An event writes, by its contract, every byte that it stored: its record met the physical half of
/// its contracts, and the event had what it requires.
proof fn lemma_stored_writes(d: Deployment, r: Run, e: EventRef, z: Addr)
    requires
        0 <= e.step < r.invocations.len() && invocation_physical(d, r.invocations[e.step as int]),
        e.unit < r.invocations[e.step as int].units.len() && e.local
            < r.invocations[e.step as int].units[e.unit as int].events.len(),
        r.invocations[e.step as int].units[e.unit as int].events[e.local as int].stores.contains(z),
        r.invocations[e.step as int].units[e.unit as int].events.len() == contract_of(
            d,
            r.invocations[e.step as int].plan,
            e.unit as int,
        ).events.len(),
    ensures
        is_event(d, r, e) && event_write_bytes(d, r, e).contains(z),
{
    let st = r.invocations[e.step as int];
    let se = st.units[e.unit as int].events[e.local as int];
    reveal(invocation_physical);
    assert(ints_hold(event_of(d, r, e).int_pre, se.m0, st.args) && event_ok(
        event_of(d, r, e),
        st.args,
        se,
    ));
    lemma_write_bytes(d, r, e);
}

/// A record with a later record on the list was submitted whole.
proof fn lemma_earlier_record_submitted_whole<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    q: int,
)
    requires
        path_state(p, d),
        0 <= q && q + 1 < p.lists.0.len(),
    ensures
        p.lists.0[q].placed.len() == p.lists.0[q].ws.len(),
{
    lemma_state(p, d);
    assert(all_but_last_placed(p.lists.0)) by {
        reveal(listed);
    }
    reveal(all_but_last_placed);
    assert(p.lists.0[q] == p.lists.0[q]);
}

/// **An item that writes a byte of a slot that a restore reads is a copy into that slot.** The slot
/// that it writes is one whole home, and so is this one. A slot is a host cache slot for all of its
/// uses or for none. `k`: the restore copy.
proof fn lemma_fill_of<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: ISet<Addr>,
    k: (int, int),
    u: (int, int),
    z: Addr,
)
    requires
        path_holds(p, d, r),
        0 <= k.0 < p.lists.0.len() && uses(p.lists.0, at, k) && listed_action(
            p.lists.0,
            k,
        ) is RestoreCopy && at.contains(z),
        0 <= u.0 < p.lists.0.len() && 0 <= u.1 < p.lists.0[u.0].placed.len() && u.1
            < p.lists.0[u.0].ws.len(),
        written_slot(p.lists.0[u.0].ws[u.1]) matches Some(dst) && dst.addrs().contains(z),
    ensures
        uses(p.lists.0, at, u) && listed_action(p.lists.0, u) is Keep && fills_slot(
            p.lists.0,
            at,
            u,
        ),
{
    let recs = p.lists.0;
    let dst = written_slot(recs[u.0].ws[u.1])->Some_0.addrs();
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_item_uses(recs, u);
    lemma_work_of_is(recs, u);
    lemma_one_slot(p, d, r, (at, k), (dst, u));
    lemma_kept_uses(p.sides, (recs, p.lists.1), at, k, u);
}

/// **Only a copy into a host cache slot writes its bytes**, for each slot that a restore reads, in
/// every run of the path, and each use knew the ones before it. The slot is a whole home made at
/// startup, and no record gives another buffer its address. So an event of a GPU, a host unit or a
/// host read that writes there was given that slot.
pub proof fn lemma_restored_slot_users_write<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
)
    requires
        path_holds(p, d, r),
    ensures
        slot_uses_knew_earlier(p.sides, (p.lists.0, p.lists.1)) && restored_slot_users_write(
            d,
            r,
            p.sides,
            p.lists.0,
        ),
{
    let recs = p.lists.0;
    lemma_path(p, d, r);
    lemma_state(p, d);
    assert forall|at: ISet<Addr>, k: (int, int)| #[trigger]
        uses(recs, at, k) && listed_action(recs, k) is RestoreCopy implies users_write(
        d,
        r,
        p.sides,
        recs,
        at,
    ) by {
        lemma_use_item(recs, at, k);
        assert forall|x: DeviceId, n: int, e: EventRef| #[trigger]
            logged(r.logs, x, n, e) && is_event(d, r, e) && !event_write_bytes(d, r, e).disjoint(
                at,
            ) implies exists|u: (int, int)| #[trigger]
            uses(recs, at, u) && listed_action(recs, u) is Keep && event_at(recs, u) == e
                && entry_at(recs, u) == n && owner_id(p.sides, log_owner_of(recs, u)) == x by {
            let z = choose|z: Addr| #[trigger]
                event_write_bytes(d, r, e).contains(z) && at.contains(z);
            lemma_one_slot(p, d, r, (at, k), (at, k));
            let u = lemma_logged_writer(p, d, r, (x, n, e), z);
            lemma_fill_of(p, d, r, at, k, u, z);
        }
        reveal(users_write);
    }
    reveal(restored_slot_users_write);
}

/// **Every slot that a restore reads is all the host memory of its event**, in every run of the
/// path.
pub proof fn lemma_restored_slots_whole<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
)
    requires
        path_holds(p, d, r),
    ensures
        restored_slots_whole(d, r, p.lists.0),
{
    let recs = p.lists.0;
    lemma_path(p, d, r);
    lemma_state(p, d);
    assert forall|at: ISet<Addr>, u: (int, int)| #[trigger]
        uses(recs, at, u) && listed_action(recs, u) is RestoreCopy implies {
        &&& host_bytes(d, r, event_at(recs, u)) == at && at != ISet::<Addr>::empty()
        &&& forall|a: Addr| #[trigger] at.contains(a) ==> is_host(d.devices, a.device)
    } by {
        lemma_use_item(recs, at, u);
        lemma_work_of_is(recs, u);
        lemma_one_slot(p, d, r, (at, u), (at, u));
        lemma_use_some(p.sides, (recs, p.lists.1), at, u);
        let a = choose|a: Addr| #[trigger] at.contains(a);
        lemma_slot_whole(p, d, r, at, u, a);
    }
    reveal(restored_slots_whole);
}

/// Control: refused if a record between the two filled the slot again.
proof fn lemma_filled_between_refused<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    jk: (int, int),
    ae: (BufferId, BufferId),
    n: nat,
    u: (int, int),
)
    requires
        jk.0 < u.0 < jk.1 && fills_slot(
            p.lists.0,
            byte_range(p.lists.2[jk.1].args.base[ae.0], n),
            u,
        ),
    ensures
        !restored_from_slot(p, jk, ae, n),
{
    reveal(restored_from_slot);
    assert(fills_slot(p.lists.0, byte_range(p.lists.2[jk.1].args.base[ae.0], n), (u.0, u.1)));
}

/// Control: refused if the record reads another slot than the one that record `jk.0` filled.
proof fn lemma_other_slot_refused<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    jk: (int, int),
    ae: (BufferId, BufferId),
    n: nat,
)
    requires
        p.lists.2[jk.1].args.base[ae.0] != p.lists.2[jk.0].args.base[ae.1],
    ensures
        !restored_from_slot(p, jk, ae, n),
{
    reveal(restored_from_slot);
}

} // verus!
