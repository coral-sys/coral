//! **What the log and the record give each upload** (`planned::uploads_given`), except what other
//! modules prove.
//!
//! The session writes a staged upload's entry as one copy call, from the slot's range to the
//! destination's, with the slot's bytes staged at the destination (`copy_entries`; `entry_says`'
//! upload case). The submission rules say that the call's words are the ones that the plan's launch
//! receives at the record's own arguments and first memory (`submitted_launches_ok`), so those
//! words are the two addresses and the length; and that the staged bytes are the bytes that the
//! event writes there (`uploads_staged`). From the words it follows that the copy's two buffers
//! have bases and its shift has a value (`lemma_copy_placed`).
//!
//! Premises proved elsewhere: the slot's bytes in the record's memory (`slots_filled`, from
//! `lemma_slots_filled`); what the GPU's log left before the upload in that memory
//! (`logs_in_records`, from `logs_there`); and the integer facts of each upload's entry, checked
//! before its record was submitted (`entries_checked`).
#[cfg(verus_keep_ghost)]
use super::{lemma_staged_is_upload, staged_run, uploads_given};
#[cfg(verus_keep_ghost)]
use crate::session::upload_checks::{copy_entry, entries_checked, has_bytes, lemma_checked_after};
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::log::log_left;
#[cfg(verus_keep_ghost)]
use crate::session::host_meets::{
    lemma_slot_range, slot_holds, upload_ends, staged_holds, upload_fits, upload_named, upload_ran,
    upload_words,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::entries::lemma_launches_on_range;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copy_form;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::meets::{form_names, named::lemma_copy_placed, CopyMove};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{ContractData, DeploymentData};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{copy_sent, staged_mem, DevRange};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{holds_at, ptr_word};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{ints_hold, views_write_bytes};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

/// Every staged entry of the logs is one copy call of a slot's bytes. This follows from
/// `entry_says`' upload case, for every entry that the runner made, and from the slot and the
/// destination having the fill's length.
#[verifier::opaque]
pub closed spec fn copy_entries(r: Run) -> bool {
    forall|dev: DeviceId, n: int|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && (#[trigger] r.logs[dev][n]) is Op
            && r.logs[dev][n]->Op_staged is Some ==> exists|
            code: Seq<u8>,
            slot: DevRange,
            dst: DevRange,
            bytes: Seq<u8>,
        | #[trigger]
            copy_entry(r.logs[dev][n], code, slot, dst, bytes)
}

/// `copy_entries`, if each staged entry has such a copy.
pub proof fn lemma_copy_entries_of(r: Run)
    requires
        forall|dev: DeviceId, n: int|
            r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && (
            #[trigger] r.logs[dev][n]) is Op && r.logs[dev][n]->Op_staged is Some ==> exists|
                code: Seq<u8>,
                slot: DevRange,
                dst: DevRange,
                bytes: Seq<u8>,
            | #[trigger]
                copy_entry(r.logs[dev][n], code, slot, dst, bytes),
    ensures
        copy_entries(r),
{
    reveal(copy_entries);
}

/// When an upload starts, its slot holds in the record's memory the bytes that its call copies:
/// `slot_holds` for every triple that the call's words and the staged bytes name.
/// `lemma_slots_filled` proves it.
// verus-lint: allow(no-new-open-spec): its giver states and reveals it in the parent module
#[verifier::opaque]
pub open spec fn slots_filled(d: Deployment, r: Run, k: nat) -> bool {
    forall|k2: int, u: int, i: int, b: Mem, nm: (Addr, Addr, Seq<u8>)|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len()
            && #[trigger] upload_ran(r, k2, u, i, b) && !unit_host_built(
            d,
            r.invocations[k2].plan,
            u,
        ) && upload_words(r, k2, u, contract_of(d, r.invocations[k2].plan, u), nm)
            && #[trigger] staged_holds(b, nm) ==> slot_holds(r, k2, u, nm)
}

/// Each upload starts, in the record's memory, from what the entries before it on its GPU's log
/// left there (`log_left`). A record's memory has the stores of the records before it and of its
/// own earlier units (`written`), so it has no later update of a table. The proof
/// (`logs_there::lemma_logs_in_records`) goes over the records in plan order, which is the order of
/// each GPU's log (`logs_in_order`), with one event for each entry: an upload leaves its staged
/// bytes, and another event stores inside what `may_store` has. That needs the other event's
/// integer precondition at its record's memory, which is physical safety of the finished records.
/// So the proof takes `unfinished_physical(d, r, k)`, and nothing that proves `unfinished_physical`
/// may use this fact.
// verus-lint: allow(no-new-open-spec): its giver, `logs_there`, states and reveals it
#[verifier::opaque]
pub open spec fn logs_in_records(d: Deployment, r: Run, k: nat) -> bool {
    forall|dev: DeviceId, n: int|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && (#[trigger] r.logs[dev][n]) is Op
            && r.logs[dev][n]->Op_staged is Some && r.logs[dev][n]->Op_at.step <= k ==> {
            let e = r.logs[dev][n]->Op_at;
            has_bytes(
                r.invocations[e.step as int].units[e.unit as int].events[e.local as int].m0,
                log_left(d, r, dev, n),
            )
        }
}

/// The log entry of a staged op on a device holds the op's staged bytes.
proof fn lemma_staged_entry(d: Deployment, r: Run, i: int) -> (at: (DeviceId, int))
    requires
        device_ran_logged_calls(d, r),
        submission_prefix_rules(d, r),
        invocations_args_ok(d, r),
        seal_physical(d),
        0 <= i < r.trace.ops.len(),
        r.trace.ops[i].staged is Some,
        !op_on_host(d, r.trace.ops[i]),
        event_of(d, r, op_ref(r.trace.ops[i])).launches.len() == 1,
        event_of(d, r, op_ref(r.trace.ops[i])) == contract_of(
            d,
            r.trace.ops[i].plan,
            r.trace.ops[i].unit as int,
        ).events[r.trace.ops[i].local as int],
    ensures
        r.logs.contains_key(at.0) && 0 <= at.1 < r.logs[at.0].len() && r.logs[at.0][at.1] is Op,
        r.logs[at.0][at.1]->Op_at == op_ref(r.trace.ops[i]),
        r.logs[at.0][at.1]->Op_staged == r.trace.ops[i].staged,
{
    let o = r.trace.ops[i];
    let e = op_ref(o);
    let dev = event_of(d, r, e).launches[0].device;
    assert(launched_on(event_of(d, r, e), dev));
    assert(parts(d, r, e).contains(dev));
    assert(!is_host(d.devices, dev)) by {
        reveal(op_on_host);
    }
    let n = choose|n: int| #[trigger] logged(r.logs, dev, n, e) && entry_ran(d, r, dev, n, o);
    assert(logged(r.logs, dev, n, e) && entry_ran(d, r, dev, n, o));
    reveal(entry_ran);
    (dev, n)
}

/// **An upload's call names its slot, its destination and its length**: the words its launch
/// receives at the record's arguments and first memory are the entry's (`calls_match_launches`),
/// and the entry is one copy call.
pub(in crate::session::host_meets) proof fn lemma_upload_call(
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    k2: int,
    u: int,
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
)
    requires
        submission_prefix_rules(d, r),
        r.logs.contains_key(at.0) && 0 <= at.1 < r.logs[at.0].len(),
        copy_entry(r.logs[at.0][at.1], c.0, c.1, c.2, c.3),
        r.logs[at.0][at.1]->Op_at == (EventRef { step: k2 as nat, unit: u as nat, local: 0 }),
        0 <= k2 && 0 <= u,
        contract_of(d, r.invocations[k2].plan, u).events[0].launches.len() == 1,
        r.invocations[k2].units[u].args == r.invocations[k2].args,
    ensures
        upload_words(
            r,
            k2,
            u,
            contract_of(d, r.invocations[k2].plan, u),
            (c.1.addr(), c.2.addr(), c.3),
        ),
        staged_holds(staged_mem(c.2, c.3), (c.1.addr(), c.2.addr(), c.3)),
{
    let e = EventRef { step: k2 as nat, unit: u as nat, local: 0 };
    let s = r.logs[at.0][at.1];
    let l = contract_of(d, r.invocations[k2].plan, u).events[0].launches[0];
    assert(submitted_launches_ok(d, r)) by {
        reveal(submission_prefix_rules);
    }
    assert(event_of(d, r, e) == contract_of(d, r.invocations[k2].plan, u).events[0]);
    assert(calls_match_launches(d, r, e, at.0, s->Op_sent));
    let call = copy_sent(c.0, seq![(c.1, c.2)]);
    let idx = launches_on(event_of(d, r, e).launches, at.0);
    lemma_launches_on_range(event_of(d, r, e).launches, at.0);
    assert(sent_matches(d, r, e, 0, call)) by {
        reveal(calls_match_launches);
        assert(s->Op_sent[0] == call);
        assert(idx[0] == 0);
    }
    assert(call.words == received(
        l,
        r.invocations[k2].args,
        r.invocations[k2].units[u].events[0].m0,
    )) by {
        reveal(sent_matches);
    }
    assert(call.words[0] == ptr_word(c.1.addr()) && call.words[1] == ptr_word(c.2.addr())
        && call.words[2] == SlotWord::Scalar(Some(c.1.len() as int), 8)) by {
        reveal(copy_sent);
        let rs = seq![(c.1, c.2)];
        assert(rs.len() == 1 && rs[0] == (c.1, c.2));
        assert(0int / 3 == 0 && 1int / 3 == 0 && 2int / 3 == 0);
    }
    let b = staged_mem(c.2, c.3);
    assert forall|i: int| 0 <= i < c.3.len() implies #[trigger] b.bytes.contains_key(
        addr_plus(c.2.addr(), i),
    ) && b.bytes[addr_plus(c.2.addr(), i)] == c.3[i] by {
        assert(c.2.addrs().contains(addr_plus(c.2.addr(), i)));
    }
}

/// **What the log and the record give each upload** (`uploads_given`).
pub proof fn lemma_uploads_given(x: DeploymentData, r: Run, k: nat)
    requires
        staged_run(x, r),
        copy_entries(r),
        slots_filled(x.den(), r, k),
        logs_in_records(x.den(), r, k),
        entries_checked(x.den(), r),
    ensures
        uploads_given(x.den(), r, k),
{
    let d = x.den();
    reveal(uploads_given);
    assert forall|k2: int, u: int, i: int, b: Mem, kd: ContractData, mv: CopyMove|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len()
            && #[trigger] upload_ran(r, k2, u, i, b) && !unit_host_built(
            d,
            r.invocations[k2].plan,
            u,
        ) && copy_form(kd) && #[trigger] form_names(kd, mv) && contract_of(
            d,
            r.invocations[k2].plan,
            u,
        ) == kd.den() implies upload_fits(r, k2, u, kd.den(), mv, b) && exists|
        nm: (Addr, Addr, Seq<u8>),
    | #[trigger]
        upload_named(r, k2, u, kd.den(), b, nm) by {
        let nm = lemma_upload_named(x, r, k, (k2, u, i), b);
        let rec = r.invocations[k2].units[u];
        lemma_copy_placed(kd, mv, rec.args, rec.events[0].m0, nm.0, nm.1);
        assert(upload_named(r, k2, u, kd.den(), b, nm));
    }
}

/// The staged bytes of an upload's entry are the bytes that its event writes, in the record's
/// memory.
proof fn lemma_staged_written(d: Deployment, r: Run, at: (DeviceId, int), ku: (int, int), b: Mem)
    requires
        submission_prefix_rules(d, r),
        r.logs.contains_key(at.0) && 0 <= at.1 < r.logs[at.0].len() && r.logs[at.0][at.1] is Op,
        0 <= ku.0 && 0 <= ku.1,
        r.logs[at.0][at.1]->Op_at == (EventRef { step: ku.0 as nat, unit: ku.1 as nat, local: 0 }),
        r.logs[at.0][at.1]->Op_staged == Some(b),
        r.invocations[ku.0].units[ku.1].args == r.invocations[ku.0].args,
    ensures
        b.bytes.dom().subset_of(
            views_write_bytes(
                r.invocations[ku.0].units[ku.1].events[0].m0,
                r.invocations[ku.0].units[ku.1].args,
                contract_of(d, r.invocations[ku.0].plan, ku.1).events[0].writes,
            ),
        ),
{
    let e = EventRef { step: ku.0 as nat, unit: ku.1 as nat, local: 0 };
    assert(submitted_launches_ok(d, r) && uploads_staged(d, r)) by {
        reveal(submission_prefix_rules);
    }
    assert(is_event(d, r, e));
    reveal(uploads_staged);
    assert(b.bytes.dom() == event_write_bytes(d, r, e));
    assert(event_of(d, r, e) == contract_of(d, r.invocations[ku.0].plan, ku.1).events[0]);
    reveal(event_write_bytes);
}

/// **An upload's facts at the record's memory**: the slot holds the entry's bytes when the unit
/// starts, so the entry's check applies there (`lemma_checked_after`).
proof fn lemma_upload_ends(
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    ku: (int, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
)
    requires
        entries_checked(d, r),
        r.logs.contains_key(at.0) && 0 <= at.1 < r.logs[at.0].len(),
        copy_entry(r.logs[at.0][at.1], c.0, c.1, c.2, c.3),
        0 <= ku.0 && 0 <= ku.1,
        r.logs[at.0][at.1]->Op_at == (EventRef { step: ku.0 as nat, unit: ku.1 as nat, local: 0 }),
        !unit_host_built(d, r.invocations[ku.0].plan, ku.1),
        r.invocations[ku.0].units[ku.1].args == r.invocations[ku.0].args,
        slot_holds(r, ku.0, ku.1, (c.1.addr(), c.2.addr(), c.3)),
        has_bytes(r.invocations[ku.0].units[ku.1].events[0].m0, log_left(d, r, at.0, at.1)),
    ensures
        upload_ends(
            contract_of(d, r.invocations[ku.0].plan, ku.1),
            r.invocations[ku.0].units[ku.1].args,
            r.invocations[ku.0].units[ku.1].events[0].m0,
            staged_mem(c.2, c.3),
        ),
{
    let st = r.invocations[ku.0];
    let (k, m0, b) = (
        contract_of(d, st.plan, ku.1),
        st.units[ku.1].events[0].m0,
        staged_mem(c.2, c.3),
    );
    reveal(upload_ends);
    assert(b.bytes.dom() =~= c.2.addrs());
    lemma_slot_range(r, ku.0, ku.1, (c.1.addr(), c.2.addr(), c.3), c.1);
    if ints_hold(k.events[0].int_pre, m0, st.args) {
        assert forall|m1: Mem|
            same_outside(m0, m1, b.bytes.dom()) && (forall|x: Addr| #[trigger]
                b.bytes.contains_key(x) ==> m1.bytes[x] == b.bytes[x]) implies #[trigger] ints_hold(
            k.events[0].int_post,
            m1,
            st.args,
        ) by {
            assert(holds_at(m1, c.2@, c.3)) by {
                reveal(holds_at);
                assert(c.2.device() == c.2@.device() && c.2.base() == c.2@.base());
                assert forall|i: int| 0 <= i < c.3.len() implies #[trigger] m1.bytes.contains_key(
                    Addr { device: c.2.device(), offset: c.2.base() + i },
                ) by {
                    let y = Addr { device: c.2.device(), offset: c.2.base() + i };
                    assert(c.2.addrs().contains(y));
                    assert(b.bytes.contains_key(y) && b.bytes[y] == c.3[i]);
                    assert(b.bytes.dom().contains(y));
                }
                assert forall|i: int| 0 <= i < c.3.len() implies #[trigger] m1.bytes[Addr {
                    device: c.2.device(),
                    offset: c.2.base() + i,
                }] == c.3[i] by {
                    let y = Addr { device: c.2.device(), offset: c.2.base() + i };
                    assert(c.2.addrs().contains(y));
                    assert(b.bytes.contains_key(y) && b.bytes[y] == c.3[i]);
                    assert(b.bytes.dom().contains(y));
                }
            }
            lemma_checked_after(d, r, at, c, m0, m1);
        }
    }
}

/// One upload: the two addresses and the bytes that its call names, and that its staged bytes are
/// the bytes that its event writes.
proof fn lemma_upload_named(x: DeploymentData, r: Run, k: nat, at: (int, int, int), b: Mem) -> (nm:
    (Addr, Addr, Seq<u8>))
    requires
        staged_run(x, r),
        copy_entries(r),
        slots_filled(x.den(), r, k),
        logs_in_records(x.den(), r, k),
        entries_checked(x.den(), r),
        0 <= at.0 <= k && at.0 < r.invocations.len() && 0 <= at.1 < r.invocations[at.0].units.len(),
        upload_ran(r, at.0, at.1, at.2, b),
        !unit_host_built(x.den(), r.invocations[at.0].plan, at.1),
    ensures
        upload_ends(
            contract_of(x.den(), r.invocations[at.0].plan, at.1),
            r.invocations[at.0].units[at.1].args,
            r.invocations[at.0].units[at.1].events[0].m0,
            b,
        ),
        upload_named(r, at.0, at.1, contract_of(x.den(), r.invocations[at.0].plan, at.1), b, nm),
        b.bytes.dom().subset_of(
            views_write_bytes(
                r.invocations[at.0].units[at.1].events[0].m0,
                r.invocations[at.0].units[at.1].args,
                contract_of(x.den(), r.invocations[at.0].plan, at.1).events[0].writes,
            ),
        ),
{
    let d = x.den();
    let (k2, u, i) = at;
    let o = r.trace.ops[i];
    let e = op_ref(o);
    let st = r.invocations[k2];
    let c = contract_of(d, st.plan, u);
    lemma_ops_name_events(d, r);
    assert(invocation_shape_ok(d, st) && invocation_args_ok(d, st));
    assert(st.units[u].args == st.args && st.units[u].events.len() == c.events.len());
    assert(e == EventRef { step: k2 as nat, unit: u as nat, local: 0 });
    assert(!op_on_host(d, o)) by {
        reveal(op_on_host);
    }
    lemma_staged_is_upload(d, r, i);
    assert(event_of(d, r, e) == c.events[0]);
    assert(c.events[0].launches.len() == 1) by {
        reveal(is_upload);
    }
    let en = lemma_staged_entry(d, r, i);
    let s = r.logs[en.0][en.1];
    reveal(copy_entries);
    let (code, slot, dst, bytes) = choose|
        code: Seq<u8>,
        slot: DevRange,
        dst: DevRange,
        bytes: Seq<u8>,
    | #[trigger]
        copy_entry(s, code, slot, dst, bytes);
    assert(copy_entry(s, code, slot, dst, bytes));
    lemma_upload_call(d, r, en, k2, u, (code, slot, dst, bytes));
    let nm = (slot.addr(), dst.addr(), bytes);
    assert(b == staged_mem(dst, bytes));
    assert(slot_holds(r, k2, u, nm)) by {
        reveal(slots_filled);
    }
    assert(has_bytes(st.units[u].events[0].m0, log_left(d, r, en.0, en.1))) by {
        reveal(logs_in_records);
        assert(r.logs[en.0][en.1] is Op);
    }
    lemma_upload_ends(d, r, en, (k2, u), (code, slot, dst, bytes));
    lemma_staged_written(d, r, en, (k2, u), b);
    nm
}

} // verus!
