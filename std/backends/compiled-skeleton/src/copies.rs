//! **The device's own calls that are no program are copies of the plan's** (`uploads_name_a_peer`,
//! `read_copied`), on the ranges that their words name. It follows from what the session proves of
//! its calls, from the plan's checks and from the story. Nothing is asked of the backend beside its
//! story, and nothing comes from an assumption about a device.
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::told::ToldDevice;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::{
    calls::EntryNote,
    history::*,
    keeps_events::*,
    laid::*,
    noted::*,
    story::*,
    told::{entries_before, follows, is_entry, theorem_held, theorem_reads},
    whole::written_down,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::{
    bounds::{input_bounds_ok, lemma_bounds_unit},
    data::DeploymentData,
    facts::{lemma_event_den, lemma_launch_den},
};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::{
    copy::{
        copies_ok, lemma_upload_den, meets::run::copy_words, peer_writes::lemma_peer_one_event,
        upload_in,
    },
    devices::{lemma_contract_den, lemma_plan_den, lemma_unit_contract},
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::{plan_verifier::lemma_access_touches, run::lemma_received_no_words};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{
    host::holds_at,
    kernel_contract::*,
    memory::*,
    plan_verifier::*,
    run::*,
    session::{call_planned, calls_ok, entry_planned},
};
#[cfg(verus_keep_ghost)]
use crate::{reads::*, uploads::uploads_name_a_peer};
use vstd::prelude::*;

verus! {

/// **Each read-back of the story names its two ranges and its length** in the three words that its
/// call received.
#[verifier::opaque]
pub open spec fn read_words_right(t: ToldDevice) -> bool {
    forall|n: int|
        0 <= n < t.story.entries.len() ==> ((
        #[trigger] t.story.entries[n]).note matches EntryNote::ReadBack { from, to, .. }
            ==> t.story.entries[n].sent.words == copy_words(from.addr(), to.at.addr(), to.at.len))
}

/// A right story's read-backs do.
pub proof fn lemma_read_words(t: ToldDevice)
    requires
        story_right(t.table, t.calls, t.dev, t.story),
    ensures
        read_words_right(t),
{
    reveal(read_words_right);
    assert forall|n: int| 0 <= n < t.story.entries.len() implies ((
    #[trigger] t.story.entries[n]).note matches EntryNote::ReadBack { from, to, .. }
        ==> t.story.entries[n].sent.words == copy_words(from.addr(), to.at.addr(), to.at.len)) by {
        let e = t.story.entries[n];
        assert(entry_right(t.table, t.calls, t.dev, mem_of(laid_at(t.story, n)), e)) by {
            reveal(story_right);
        }
        reveal(entry_right);
        if let EntryNote::ReadBack { from, to, .. } = e.note {
            assert(e.sent.words =~= copy_words(from.addr(), to.at.addr(), to.at.len));
        }
    }
}

/// Where call `i`, a read, copied from: the range of its entry.
pub closed spec fn read_source(t: ToldDevice, h: History, i: int) -> Addr {
    t.story.entries[entries_before(h, i)].note->ReadBack_from.addr()
}

/// Call `i` of the device stands at an op of its log, with what its entry of the story received and
/// staged.
proof fn lemma_stands(d: Deployment, t: ToldDevice, r: Run, h: History, i: int) -> (n: int)
    requires
        written_down(d, t, r, h),
        0 <= i < h.acts.len(),
        !(h.acts[i].work is Host),
    ensures
        r.logs.contains_key(t.dev) && 0 <= n < r.logs[t.dev].len(),
        r.logs[t.dev][n] matches Submission::Op { at, sent, staged, .. } && at == h.acts[i].at
            && sent == seq![t.story.entries[entries_before(h, i)].sent] && staged == staged_by(
            t.story.entries[entries_before(h, i)].note,
        ),
        0 <= entries_before(h, i) < t.story.entries.len(),
        is_entry(t, h, i, entries_before(h, i)),
        act_named(d, r, h.acts[i]),
{
    let (a, k, log) = (h.acts[i], entries_before(h, i), r.logs[t.dev]);
    reveal(written_down);
    assert(act_named(d, r, a)) by {
        reveal(tells);
    }
    assert(is_entry(t, h, i, k)) by {
        reveal(follows);
    }
    reveal(is_entry);
    assert(r.logs.contains_key(t.dev) && log_tells(t, log) && exists|n: int| #[trigger]
        logged(r.logs, t.dev, n, a.at) && ops_before(log, n) == k) by {
        reveal(calls_in_log);
    }
    let n = choose|n: int| #[trigger] logged(r.logs, t.dev, n, a.at) && ops_before(log, n) == k;
    reveal(log_tells);
    reveal(entry_has);
    n
}

/// **The words of call `i` of the device are its launch's, at any memory**: they are what the
/// session proves of each call that it submitted (`calls_ok`), and no word of a sealed launch hangs
/// on memory.
pub proof fn lemma_call_words(d: Deployment, t: ToldDevice, r: Run, h: History, i: int, m: Mem)
    requires
        calls_ok(d, r),
        seal_physical(d),
        written_down(d, t, r, h),
        !is_host(d.devices, t.dev),
        0 <= i < h.acts.len(),
        !(h.acts[i].work is Host),
    ensures
        ({
            let (a, e) = (h.acts[i], t.story.entries[entries_before(h, i)]);
            &&& a.event.launches.len() == 1 && a.event.launches[0].device == t.dev
            &&& e.sent.code == a.event.launches[0].digest
            &&& e.sent.words == received(a.event.launches[0], a.args, m)
        }),
{
    let n = lemma_stands(d, t, r, h, i);
    let (a, log) = (h.acts[i], r.logs[t.dev]);
    let e = t.story.entries[entries_before(h, i)];
    assert(entry_planned(d, r, t.dev, log[n])) by {
        reveal(calls_ok);
    }
    reveal(entry_planned);
    reveal(act_named);
    let (ls, sent) = (a.event.launches, log[n]->Op_sent);
    let ix = launches_on(ls, t.dev);
    assert(sent[0] == e.sent && call_planned(d, r, t.dev, sent[0], (a.at, ix[0])));
    assert(ix[0] == 0);
    reveal(sent_matches);
    let (q, u, j) = (a.plan as int, a.at.unit as int, a.at.local as int);
    assert(contract_of(d, q as nat, u).events[j] == a.event);
    assert(launch_terms_static(ls[0])) by {
        reveal(events_touch_own_devices);
        reveal(event_launches_ok);
    }
    let m0 = r.invocations[a.at.step as int].units[u].events[j].m0;
    lemma_received_no_words(ls[0], a.args, m0, m);
}

/// **Each upload is of an event whose launch names a peer**: the log notes its staged bytes, and
/// only an upload of the plan stages any.
pub proof fn lemma_uploads_named(d: Deployment, t: ToldDevice, r: Run, h: History)
    requires
        submitted_launches_ok(d, r),
        written_down(d, t, r, h),
    ensures
        uploads_name_a_peer(h),
{
    reveal(uploads_name_a_peer);
    assert forall|i: int|
        0 <= i < h.acts.len() && (
        #[trigger] h.acts[i]).work is Upload implies h.acts[i].event.launches[0].peer is Some by {
        let n = lemma_stands(d, t, r, h, i);
        reveal(is_entry);
        assert(r.logs[t.dev][n]->Op_staged is Some);
        assert(is_upload(d, r, h.acts[i].at));
        reveal(is_upload);
        reveal(act_named);
    }
}

/// The launch of call `i`, a read, names a peer: its second word points to a buffer that lies
/// elsewhere than the device.
proof fn lemma_read_peer(x: DeploymentData, t: ToldDevice, r: Run, h: History, i: int, to: Addr)
    requires
        calls_ok(x.den(), r),
        seal_physical(x.den()),
        invocations_args_ok(x.den(), r),
        written_down(x.den(), t, r, h),
        !is_host(x.den().devices, t.dev),
        0 <= i < h.acts.len(),
        !(h.acts[i].work is Host),
        t.story.entries[entries_before(h, i)].sent.words.len() == 3,
        t.story.entries[entries_before(h, i)].sent.words[1] == SlotWord::Ptr(Some(to)),
        to.device != t.dev,
    ensures
        h.acts[i].event.launches[0].peer is Some,
{
    let (d, a, m) = (x.den(), h.acts[i], mem_of(h.acts[i].held));
    lemma_call_words(d, t, r, h, i, m);
    let _n = lemma_stands(d, t, r, h, i);
    reveal(act_named);
    reveal(received);
    let (l, f) = (a.event.launches[0], d.plans[a.plan as int].frame);
    assert(received(l, a.args, m)[1] == SlotWord::Ptr(Some(to)));
    assert(l.slots[1] is Ptr);
    let b = l.slots[1]->Ptr_buffer;
    assert(a.args.base.contains_key(b) && a.args.base[b].device == to.device);
    let (q, u, j) = (a.plan as int, a.at.unit as int, a.at.local as int);
    assert(contract_of(d, q as nat, u).events[j] == a.event);
    assert(event_launches_ok(d.devices, f, a.event) && event_on_devices(f, a.event)) by {
        reveal(events_touch_own_devices);
    }
    assert(event_accesses(a.event, b) && reaches(l, buffer_device(f, b))) by {
        reveal(event_launches_ok);
        assert(a.event.launches[0].slots[1] is Ptr);
    }
    lemma_access_touches(a.event, b);
    assert(f.buffers.contains_key(b)) by {
        reveal(event_on_devices);
    }
    assert(invocation_args_ok(d, r.invocations[a.at.step as int]));
    assert(args_ok(d, a.plan, a.args));
    assert(a.args.base[b].device == buffer_device(f, b));
}

/// A call whose contract is an upload in the plan's data is one in the core's words.
proof fn lemma_upload_is_one(x: DeploymentData, r: Run, a: BegunCall)
    requires
        copies_ok(x),
        input_bounds_ok(x),
        act_named(x.den(), r, a),
        a.event.launches[0].peer is Some,
        upload_in(
            x.devices@,
            x.plans@[a.plan as int].frame,
            contract_data(x, a.plan as int, a.at.unit as int),
        ),
    ensures
        is_upload(x.den(), r, a.at),
{
    let (d, q, u) = (x.den(), a.plan as int, a.at.unit as int);
    let c = contract_data(x, q, u);
    lemma_read_contract(x, r, a);
    lemma_upload_den(x, x.plans@[q].frame, c);
    let f = d.plans[q].frame;
    assert(f == x.plans@[q].frame.den());
    let (w, b) = choose|w: int, b: BufferId|
        0 <= w < a.event.writes.len() && #[trigger] cells_in(a.event.writes[w].write_units, b)
            && !is_host(d.devices, buffer_device(f, b));
    assert(cells_in(a.event.writes[w].write_units, b) && !is_host(d.devices, buffer_device(f, b)));
    assert(event_of(d, r, a.at) == a.event && a.event.launches.len() == 1
        && r.invocations[a.at.step as int].plan == a.plan) by {
        reveal(act_named);
    }
    reveal(is_upload);
}

/// Bytes that a memory holds at a range are there byte for byte, from the range's first address on.
proof fn lemma_bytes_there(m: Mem, from: MemRange, bytes: Seq<u8>)
    requires
        holds_at(m, from, bytes),
    ensures
        bytes.len() == from.len,
        forall|z: int|
            0 <= z < bytes.len() ==> m.bytes.contains_key(#[trigger] addr_plus(from.addr(), z))
                && m.bytes[addr_plus(from.addr(), z)] == bytes[z],
{
    reveal(holds_at);
    assert forall|z: int| 0 <= z < bytes.len() implies m.bytes.contains_key(
        #[trigger] addr_plus(from.addr(), z),
    ) && m.bytes[addr_plus(from.addr(), z)] == bytes[z] by {
        let y = Addr { device: from.device(), offset: from.base() + z };
        assert(addr_plus(from.addr(), z) == y);
        assert(m.bytes[y] == bytes[z]);
    }
}

/// **Call `i`, a read, is a copy of the plan's that is no upload**, from the range of its entry to
/// the range that it laid, with just the bytes that the memory had there.
proof fn lemma_read_is_copy(x: DeploymentData, t: ToldDevice, r: Run, h: History, i: int)
    requires
        calls_ok(x.den(), r),
        seal_physical(x.den()),
        copies_ok(x),
        input_bounds_ok(x),
        invocations_args_ok(x.den(), r),
        uploads_staged(x.den(), r),
        written_down(x.den(), t, r, h),
        story_right(t.table, t.calls, t.dev, t.story),
        read_words_right(t),
        !is_host(x.den().devices, t.dev),
        0 <= i < h.acts.len(),
        h.acts[i].work is Read,
    ensures
        read_copied(x, h.acts[i], read_source(t, h, i)),
{
    let (d, a, k) = (x.den(), h.acts[i], entries_before(h, i));
    let e = t.story.entries[k];
    let n = lemma_stands(d, t, r, h, i);
    assert(follows(t, h)) by {
        reveal(written_down);
    }
    theorem_reads(t, h, i);
    theorem_held(t, h);
    assert(mem_of(a.held) == mem_of(laid_before(h, i))) by {
        reveal(held_is_memory);
    }
    let (from, to) = (e.note->ReadBack_from, e.note->ReadBack_to);
    assert(entry_right(t.table, t.calls, t.dev, mem_of(laid_at(t.story, k)), e)) by {
        reveal(story_right);
    }
    reveal(entry_right);
    assert(e.sent.words == copy_words(from.addr(), to.at.addr(), to.at.len)) by {
        reveal(read_words_right);
    }
    lemma_call_words(d, t, r, h, i, mem_of(a.held));
    lemma_read_peer(x, t, r, h, i, to.at.addr());
    lemma_read_contract(x, r, a);
    let (q, u) = (a.plan as int, a.at.unit as int);
    let c = contract_data(x, q, u);
    if upload_in(x.devices@, x.plans@[q].frame, c) {
        lemma_upload_is_one(x, r, a);
        assert(e.note is ReadBack && staged_by(e.note) is None);
        assert(r.logs[t.dev][n]->Op_staged is None);
        assert(false) by {
            reveal(uploads_staged);
            reveal(act_named);
        }
    }
    lemma_bytes_there(mem_of(laid_before(h, i)), from, to.bytes);
    reveal(read_copied);
}

/// The contract of a call whose launch names a peer, as plan data: it has that one event.
proof fn lemma_read_contract(x: DeploymentData, r: Run, a: BegunCall)
    requires
        copies_ok(x),
        input_bounds_ok(x),
        act_named(x.den(), r, a),
        a.event.launches[0].peer is Some,
    ensures
        ({
            let c = contract_data(x, a.plan as int, a.at.unit as int);
            &&& c.events@.len() == 1 && c.events@[0].launches@.len() > 0
                && c.events@[0].launches@[0].peer is Some
            &&& a.event == c.den().events[0]
            &&& x.den().plans[a.plan as int].frame == x.plans@[a.plan as int].frame.den()
        }),
{
    reveal(act_named);
    let (q, u, j) = (a.plan as int, a.at.unit as int, a.at.local as int);
    lemma_plan_den(x.plans@[q]);
    assert(x.den().plans[q] == x.plans@[q].den());
    lemma_bounds_unit(x, q, u);
    lemma_unit_contract(x, q, u);
    let c = contract_data(x, q, u);
    lemma_contract_den(c);
    lemma_event_den(c.events@[j]);
    lemma_launch_den(c.events@[j].launches@[0]);
    assert(a.event == c.events@[j].den());
    lemma_peer_one_event(x, x.plans@[q].units@[u].contract.0 as int, j, 0);
}

/// **Every read of the history is a copy of the plan's.**
pub proof fn lemma_reads_copied(x: DeploymentData, t: ToldDevice, r: Run, h: History)
    requires
        calls_ok(x.den(), r),
        seal_physical(x.den()),
        copies_ok(x),
        input_bounds_ok(x),
        invocations_args_ok(x.den(), r),
        uploads_staged(x.den(), r),
        written_down(x.den(), t, r, h),
        story_right(t.table, t.calls, t.dev, t.story),
        read_words_right(t),
        !is_host(x.den().devices, t.dev),
    ensures
        forall|i: int|
            0 <= i < h.acts.len() && ended(#[trigger] h.acts[i]) && h.acts[i].work is Read
                ==> read_copied(x, h.acts[i], read_source(t, h, i)),
{
    assert forall|i: int|
        0 <= i < h.acts.len() && ended(#[trigger] h.acts[i])
            && h.acts[i].work is Read implies read_copied(x, h.acts[i], read_source(t, h, i)) by {
        lemma_read_is_copy(x, t, r, h, i);
    }
}

} // verus!
