//! One host's side of a session: its submission log, and the one way a host unit runs. A session
//! has one or more hosts (the thread that reads emissions has its own) and one or more devices;
//! each host's log is here, beside the device handles, never inside one (two devices would give two
//! logs for one host). `run_host_unit` makes the host kernel's run the work of `run_host`, so the
//! unit is recorded in the host's log after the evidence it waits on, and its `Done` comes back
//! with the slot it wrote. It is a unit that writes a staging slot of its own host; the read of an
//! emission (no destination slot, on the reading thread's host) is `run_host_read`.
use crate::plugin::backend::{Backend, DevRange, Fault, HostKernel};
use crate::plugin::fill::{FillSlot, HostReadPermit};
use crate::plugin::host_sources::LiveHostSlice;
use coral_runtime_submission::registration::DeviceRegistration;
use coral_runtime_submission::tokens::{record_saw, run_host, Done, Log};
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::{
    entry_dones, held_in, held_known, held_waits, num_after, recorded, Submitted,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{is_host, Deployment};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::Addr;
use coral_spec::execution::memory::{Args, DeviceId};
use coral_spec::execution::run::EventRef;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    entry_num, finished, logged, op_ref, parts, submissions_at_most_once, DeviceOp, Run, Sent,
    SessionId, Submission, SubmitLog,
};
use vstd::prelude::*;

pub mod built_of;
pub mod on_past;

#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{
    host_entries_own, host_work_did, in_slot, names_honest, source_byte, sources_apart, unit_sized,
};
use coral_spec::execution::host::HostWorkEntry;

verus! {

/// One host's submission log in one session: one per session and host, made once by the session's
/// opener and never replaced (it is not `Clone`).
pub struct HostSide {
    log: Log,
    /// What each entry's work was, entry by entry: only this file appends to it, with the entry.
    ran: Ghost<Seq<HostWorkEntry>>,
    /// The host, by index of the deployment's table (the log's, kept as a value for the sides' row
    /// map).
    host_id: u64,
}

/// One host unit's call: its occurrence, its source, the record's arguments, and the evidence that
/// it waits on. With `src` the source's range, the entry's call is the kernel's own `sent(u, src,
/// slot range)`. `run_host_unit` requires `binds(u, args, src, slot range)`; the caller also
/// proves, for the unit `u` that it runs, that the contract of `at` is `k.contract(u)`. The source
/// is apart from every buffer that the session gave at open, since `HostAddresses` made its
/// address.
pub struct HostCall<'a> {
    /// The occurrence. The call only records it: that the unit is the plan's at that place is the
    /// session's to prove (the host arm of `coral-runtime-execution`'s `built_item`).
    pub at: Ghost<EventRef>,
    /// The source: its bytes and their host range (a record's inbox block, or a weight's whole
    /// bytes in the checkpoint file, also for a unit that cuts a part out of it), as the session's
    /// `HostAddresses` gave it.
    pub from: LiveHostSlice<'a>,
    /// The record's arguments, under which the unit binds.
    pub args: Ghost<Args>,
    /// The evidence the unit waits on.
    pub dones: Tracked<Seq<&'a Done>>,
}

/// **The host read's code digest**, the `host_read_digest` a plan target carries. The read is
/// `HostSide::run_host_read`, Rust of this crate, so there is no binary to hash: the digest is the
/// read's name, `coral/host-read`, then zeros. It only names which host code a launch runs.
/// (Spelled as numbers: Verus takes no byte string.)
pub const HOST_READ_DIGEST: [u8; 32] = [
    99,
    111,
    114,
    97,
    108,
    47,
    104,
    111,
    115,
    116,
    45,
    114,
    101,
    97,
    100,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
];

/// One host read's call: its occurrence, the code of the plan's read unit (its launch has no words,
/// grid or block), and the evidence it waits on (the readback that filled the slot among it).
pub struct HostRead<'a> {
    /// The occurrence.
    pub at: Ghost<EventRef>,
    /// The digest of the read unit's launch.
    pub code: Ghost<Seq<u8>>,
    /// The evidence the read waits on.
    pub dones: Tracked<Seq<&'a Done>>,
}

/// Which host read some bytes came from: entry `n` of host `host_id`'s log, which is occurrence
/// `at` and read slot range `src`. It names no session, so reads of two sessions can look the same
/// here. A caller ties the bytes to its own session by the promise that they are the ones its log
/// entry holds (`Sides::host_read` in `coral-runtime-runner`), never by this value alone.
pub ghost struct ReadOf {
    /// The host.
    pub host_id: DeviceId,
    /// The entry's place in the host's log.
    pub n: nat,
    /// The occurrence.
    pub at: EventRef,
    /// The read slot's range.
    pub src: DevRange,
}

/// **The bytes one logged host read returned**, with the read they came from.
/// `HostSide::run_host_read` alone makes one, so bytes in this form came from a read that the log
/// shows. Bytes in hand are not enough:
///
/// ```compile_fail,E0451
/// use coral_runtime_plugin::plugin::host::HostReadBytes;
/// use vstd::prelude::Ghost;
/// fn made_up(bytes: Vec<u8>) -> HostReadBytes {
///     HostReadBytes { bytes, of: Ghost::assume_new() }
/// }
/// ```
///
/// It is not `Clone`, so one read is not told as two:
///
/// ```compile_fail,E0277
/// use coral_runtime_plugin::plugin::host::HostReadBytes;
/// fn cloned<T: Clone>(_: &T) {}
/// fn twice(b: &HostReadBytes) {
///     cloned(b);
/// }
/// ```
///
/// Any crate can look at the bytes, and nobody can change them:
///
/// ```
/// use coral_runtime_plugin::plugin::host::HostReadBytes;
/// fn first(b: &HostReadBytes) -> Option<u8> {
///     b.as_slice().first().copied()
/// }
/// ```
pub struct HostReadBytes {
    bytes: Vec<u8>,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, which only proofs read"))]
    of: Ghost<ReadOf>,
}

impl HostReadBytes {
    /// The bytes.
    // verus-lint: allow(bytes): the bytes of a host slot, as `SlotView.bytes` holds them
    pub closed spec fn view(&self) -> Seq<u8> {
        self.bytes@
    }

    /// The read they came from.
    pub closed spec fn of(&self) -> ReadOf {
        self.of@
    }

    /// The bytes.
    pub fn as_slice(&self) -> (b: &[u8])
        ensures
            b@ == self@,
    {
        self.bytes.as_slice()
    }
}

/// The one call a host read's entry records: the read unit's code, no words, no grid or block.
// verus-lint: allow(no-new-open-spec): the entry's call; the claim compares it with the plan's read launch
// verus-lint: allow(bytes): the code is a launch digest, as `Sent.code` holds it
pub open spec fn read_sent(code: Seq<u8>) -> Seq<Sent> {
    seq![Sent { code, words: Seq::empty(), grid: Seq::empty(), block: Seq::empty(), comm: None }]
}

/// No op before op `i` of the trace stores into the source of unit `w`. Only its own source counts,
/// and only the ops before it: a later op cannot change the bytes the unit started from.
#[verifier::opaque]
pub open spec fn source_unwritten(r: Run, w: HostWorkEntry, i: int) -> bool {
    forall|j: int, a: Addr|
        0 <= j < i && #[trigger] source_byte(w, a) is Some ==> !(
        #[trigger] r.trace.ops[j].event.stores.contains(a))
}

/// The sources of the host units in `ran` are named honestly: each unit's bytes are as long as its
/// source range; two units given bytes at one address were given the same byte there (a fresh name
/// for each inbox block, one name for a weight); and no op of the trace stores into a unit's
/// source. Owed by `Sides`' invariant (which picks the names) and by every op staying in its event.
/// It gives `names_honest` and, at every op, `source_unwritten` (`lemma_sources_named`), the
/// condition of `host_work_did`'s source clause.
#[verifier::opaque]
pub open spec fn sources_named_ok(r: Run, ran: IMap<(DeviceId, int), HostWorkEntry>) -> bool {
    &&& forall|k: (DeviceId, int)| #[trigger] ran.contains_key(k) ==> unit_sized(ran[k])
    &&& forall|k1: (DeviceId, int), k2: (DeviceId, int), a: Addr|
        ran.contains_key(k1) && ran.contains_key(k2) && #[trigger] source_byte(ran[k1], a) is Some
            && #[trigger] source_byte(ran[k2], a) is Some ==> source_byte(ran[k1], a)
            == source_byte(ran[k2], a)
    &&& forall|k: (DeviceId, int), a: Addr, i: int|
        ran.contains_key(k) && #[trigger] source_byte(ran[k], a) is Some && 0 <= i
            < r.trace.ops.len() ==> !(#[trigger] r.trace.ops[i].event.stores.contains(a))
}

/// The whole-trace form gives the condition of the source clause at every op.
pub proof fn lemma_sources_named(
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    k: (DeviceId, int),
    i: int,
)
    requires
        sources_named_ok(r, ran),
        ran.contains_key(k),
        i <= r.trace.ops.len(),
    ensures
        names_honest(ran),
        source_unwritten(r, ran[k], i),
{
    reveal(sources_named_ok);
    reveal(names_honest);
    reveal(source_unwritten);
}

/// Control of `source_unwritten`: an op before the unit that stores into its source makes the
/// condition false.
proof fn lemma_earlier_store(r: Run, w: HostWorkEntry, i: int, j: int, a: Addr)
    requires
        0 <= j < i,
        source_byte(w, a) is Some,
        r.trace.ops[j].event.stores.contains(a),
    ensures
        !source_unwritten(r, w, i),
{
    reveal(source_unwritten);
}

/// Control of `names_honest`: two units given different bytes under one source range are not named
/// honestly, so `host_work_did`'s source clause says nothing of them.
proof fn lemma_one_name_two_contents(
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    k1: (DeviceId, int),
    k2: (DeviceId, int),
    src: DevRange,
    f1: Seq<u8>,
    f2: Seq<u8>,
)
    requires
        ran.contains_key(k1),
        ran.contains_key(k2),
        ran[k1] == (HostWorkEntry::Unit { src: src@, from: f1, dst: src@, after: f1 }),
        ran[k2] == (HostWorkEntry::Unit { src: src@, from: f2, dst: src@, after: f2 }),
        f1.len() == src.len(),
        f2.len() == src.len(),
        f1 != f2,
    ensures
        !names_honest(ran),
        !sources_named_ok(r, ran),
{
    if forall|j: int| 0 <= j < f1.len() ==> f1[j] == f2[j] {
        assert(f1 =~= f2);
    }
    let j = choose|j: int| 0 <= j < f1.len() && f1[j] != f2[j];
    let a = Addr { device: src.device(), offset: src.base() + j };
    assert(src.addrs().contains(a));
    assert(source_byte(ran[k1], a) == Some(f1[j]));
    assert(source_byte(ran[k2], a) == Some(f2[j]));
    reveal(names_honest);
    reveal(sources_named_ok);
}

/// Control of a read's finished clause: a finished read that left a byte of its slot unloaded did
/// not do what `host_work_did` says.
proof fn lemma_read_left_a_byte(src: DevRange, bytes: Seq<u8>, o: DeviceOp, a: Addr, named: bool)
    requires
        finished(o),
        src.addrs().contains(a),
        !o.event.loads.contains(a),
    ensures
        !host_work_did(HostWorkEntry::Read { src: src@, bytes }, o, named),
{
    reveal(host_work_did);
}

/// Control of `host_entries_own`: a host entry that names an event with a part on another device.
proof fn lemma_host_entry_other_part(
    d: Deployment,
    r: Run,
    h: DeviceId,
    n: int,
    e: EventRef,
    y: DeviceId,
)
    requires
        is_host(d.devices, h),
        logged(r.logs, h, n, e),
        parts(d, r, e).contains(y),
        y != h,
    ensures
        !host_entries_own(d, r),
{
    reveal(host_entries_own);
}

/// Control of the gate: an occurrence logged twice on one host makes `submissions_at_most_once`
/// false, so the gated clauses say nothing of that run.
proof fn lemma_logged_twice(r: Run, dev: DeviceId, n: int, n2: int, e: EventRef)
    requires
        logged(r.logs, dev, n, e),
        logged(r.logs, dev, n2, e),
        n != n2,
    ensures
        !submissions_at_most_once(r),
{
    reveal(submissions_at_most_once);
}

/// Control of `sources_apart`: a source that shares a byte with a unit's slot.
proof fn lemma_source_in_slot(
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    k1: (DeviceId, int),
    k2: (DeviceId, int),
    a: Addr,
)
    requires
        ran.contains_key(k1),
        ran.contains_key(k2),
        source_byte(ran[k1], a) is Some,
        in_slot(ran[k2], a),
    ensures
        !sources_apart(ran),
{
    reveal(sources_apart);
}

/// **What the host work did, in the trace's own memory**: every host op whose entry `ran` names did
/// what `host_work_did` says, its source held what it was given, and no op before it stored there.
/// This is what the trusted record of host work gives once every op of the run met its entry facts.
/// A reader of what host work did uses this and not the trusted statement.
#[verifier::opaque]
pub open spec fn host_works_did(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    forall|h: DeviceId, n: int, i: int|
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            h,
            n,
            op_ref(r.trace.ops[i]),
        ) && ran.contains_key((h, n)) ==> host_work_did(ran[(h, n)], r.trace.ops[i], true)
            && source_unwritten(r, ran[(h, n)], i)
}

/// Entry `n` of `ran` is a `Saw` exactly when entry `n` of the log is: a `Saw` was run only where
/// one was logged. And a unit left as many bytes as its slot has.
pub closed spec fn ran_matches(ran: Seq<HostWorkEntry>, log: SubmitLog) -> bool {
    &&& forall|n: int|
        0 <= n < ran.len() && n < log.len() ==> ((#[trigger] ran[n]) is Saw <==> log[n] is Saw)
    &&& forall|n: int| 0 <= n < ran.len() ==> slot_filled(#[trigger] ran[n])
}

/// A unit left as many bytes as its slot has.
// verus-lint: allow(no-new-open-spec): one equation, which a reader of `HostSide::lemma_ran_filled` takes as stated
pub open spec fn slot_filled(w: HostWorkEntry) -> bool {
    w matches HostWorkEntry::Unit { dst, after, .. } ==> after.len() == dst.len
}

/// One more entry, with its work, keeps it.
proof fn lemma_ran_matches_push(
    ran: Seq<HostWorkEntry>,
    log: SubmitLog,
    w: HostWorkEntry,
    s: Submission,
)
    requires
        ran_matches(ran, log),
        ran.len() == log.len(),
        w is Saw <==> s is Saw,
        slot_filled(w),
    ensures
        ran_matches(ran.push(w), log.push(s)),
{
    assert forall|n: int| 0 <= n < ran.len() + 1 implies slot_filled(#[trigger] ran.push(w)[n]) by {
        if n < ran.len() {
            assert(slot_filled(ran[n]));
        }
    }
    assert forall|n: int| 0 <= n < ran.len() + 1 && n < log.len() + 1 implies ((#[trigger] ran.push(
        w,
    )[n]) is Saw <==> log.push(s)[n] is Saw) by {
        if n < ran.len() {
            assert(ran.push(w)[n] == ran[n] && log.push(s)[n] == log[n]);
        }
    }
}

/// Each unit of `ran` wrote a slot on `host`.
#[verifier::opaque]
pub closed spec fn slots_here(ran: Seq<HostWorkEntry>, host: DeviceId) -> bool {
    forall|n: int|
        0 <= n < ran.len() ==> (#[trigger] ran[n] matches HostWorkEntry::Unit { dst, .. }
            ==> dst.device() == host)
}

/// One more entry, whose slot is on the host if it has one, keeps it.
proof fn lemma_slots_here_push(ran: Seq<HostWorkEntry>, host: DeviceId, w: HostWorkEntry)
    requires
        slots_here(ran, host),
        w matches HostWorkEntry::Unit { dst, .. } ==> dst.device() == host,
    ensures
        slots_here(ran.push(w), host),
{
    reveal(slots_here);
    assert forall|n: int| 0 <= n < ran.len() + 1 implies (#[trigger] ran.push(
        w,
    )[n] matches HostWorkEntry::Unit { dst, .. } ==> dst.device() == host) by {
        if n < ran.len() {
            assert(ran.push(w)[n] == ran[n]);
        }
    }
}

/// Control: a unit whose slot is on another host is refused.
proof fn lemma_slot_elsewhere_refused(ran: Seq<HostWorkEntry>, host: DeviceId, n: int)
    requires
        0 <= n < ran.len(),
        ran[n] matches HostWorkEntry::Unit { dst, .. } && dst.device() != host,
    ensures
        !slots_here(ran, host),
{
    reveal(slots_here);
}

impl HostSide {
    /// The side of the host and session `registration` is of. Only startup makes one.
    pub(super) fn new(registration: DeviceRegistration) -> (h: HostSide)
        ensures
            h.wf(),
            h.sid() == registration.sid(),
            h.host() == DeviceId(registration.at() as nat),
            h.log() == Seq::<Submission>::empty(),
            h.ran() == Seq::<HostWorkEntry>::empty(),
    {
        let host_id = registration.device_id();
        let (log, _, _, _) = registration.into_records();
        proof {
            reveal(slots_here);
        }
        HostSide { log, ran: Ghost(Seq::empty()), host_id }
    }

    /// The host, by index of the deployment's table.
    pub fn host_id(&self) -> (h: u64)
        requires
            self.wf(),
        ensures
            DeviceId(h as nat) == self.host(),
    {
        self.host_id
    }

    /// The host's log.
    pub closed spec fn log(&self) -> SubmitLog {
        self.log.entries()
    }

    /// The session.
    pub closed spec fn sid(&self) -> SessionId {
        self.log.sid()
    }

    /// The host.
    pub closed spec fn host(&self) -> DeviceId {
        self.log.dev()
    }

    /// What each entry's work was: entry `n` of the log did `ran()[n]`.
    pub closed spec fn ran(&self) -> Seq<HostWorkEntry> {
        self.ran@
    }

    /// The log is well formed, and every entry's work is kept: a `Saw` was run exactly where one
    /// was logged, and each unit wrote a slot on this host.
    pub closed spec fn wf(&self) -> bool {
        self.log.wf() && self.ran@.len() == self.log.entries().len() && self.host_id as nat
            == self.log.dev().0 && ran_matches(self.ran@, self.log.entries()) && slots_here(
            self.ran@,
            self.log.dev(),
        )
    }

    /// **Entry `n`'s work is a `Saw` exactly when entry `n` is a `Saw`** (nothing ran at a `Saw`
    /// entry, and a `Saw` was run only at one).
    pub proof fn lemma_ran_saw(&self, n: int)
        requires
            self.wf(),
            0 <= n < self.log().len(),
        ensures
            n < self.ran().len(),
            self.ran()[n] is Saw <==> self.log()[n] is Saw,
    {
    }

    /// **Each unit left as many bytes as its slot has**, whatever came after it.
    pub proof fn lemma_ran_filled(&self, n: int)
        requires
            self.wf(),
            0 <= n < self.ran().len(),
        ensures
            slot_filled(self.ran()[n]),
    {
    }

    /// The slot that a unit wrote is on this host.
    pub proof fn lemma_ran_here(&self, n: int)
        requires
            self.wf(),
            0 <= n < self.ran().len(),
        ensures
            self.ran()[n] matches HostWorkEntry::Unit { dst, .. } ==> dst.device() == self.host(),
    {
        reveal(slots_here);
    }

    /// Every entry's work is kept.
    pub proof fn lemma_ran_len(&self)
        requires
            self.wf(),
        ensures
            self.ran().len() == self.log().len(),
    {
    }

    /// Run unit `u` of host kernel `k` from `c.from` into slot `dst`, after the evidence
    /// `c.dones`, recorded in the host's log as occurrence `c.at`. Returns the unit's `Done` and
    /// the slot it wrote.
    pub fn run_host_unit<B: Backend, K: HostKernel<B>>(
        &mut self,
        b: &B,
        k: &K,
        u: &K::Unit,
        c: HostCall,
        dst: B::Slot,
    ) -> (r: (Tracked<Done>, B::Slot))
        requires
            old(self).wf(),
            old(self).host() == b.view().host,
            forall|i: int|
                0 <= i < c.dones@.len() ==> (#[trigger] c.dones@[i]).sid() == old(self).sid(),
            c.from.sid() == old(self).sid(),
            c.from.range().device() == b.view().host,
            B::slot(&dst).bytes.len() == B::slot(&dst).range.len(),
            // The slot is this handle's, on this host: else the write would be missing from the log
            // that ought to show it.
            old(self).sid() == b.view().sid,
            B::slot(&dst).on == (b.view().sid, b.view().device, b.view().number),
            B::slot(&dst).range.device() == old(self).host(),
            k.binds(*u, c.args@, c.from.range(), B::slot(&dst).range),
        ensures
            final(self).wf(),
            final(self).sid() == old(self).sid() && final(self).host() == old(self).host(),
            final(self).log() == old(self).log().push(final(self).log().last()),
            final(self).ran() == old(self).ran().push(
                HostWorkEntry::Unit {
                    src: c.from.range()@,
                    from: c.from@,
                    dst: B::slot(&dst).range@,
                    after: B::slot(&r.1).bytes,
                },
            ),
            num_after(
                old(self).log(),
                held_known(Seq::empty(), c.dones@),
                entry_num(final(self).log().last()),
            ),
            final(self).log().last() == (Submission::Op {
                at: c.at@,
                num: entry_num(final(self).log().last()),
                stream: 0,
                sent: k.sent(*u, c.from.range(), B::slot(&dst).range),
                staged: None,
                waits: held_waits(Seq::empty(), c.dones@),
                known: held_known(Seq::empty(), c.dones@),
            }),
            r.0@.tokens() == entry_dones(
                old(self).sid(),
                old(self).host(),
                final(self).log().last(),
            ),
            k.runs(*u, c.from@, c.from.range(), B::slot(&r.1)),
            B::slot(&r.1).device == B::slot(&dst).device && B::slot(&r.1).range == B::slot(
                &dst,
            ).range && B::slot(&r.1).holds is None && B::slot(&r.1).on == B::slot(&dst).on,
            B::slot(&r.1).bytes.len() == B::slot(&dst).bytes.len(),
    {
        let from = c.from;
        let args = c.args;
        let ghost s0 = B::slot(&dst);
        let work = move || -> (d: B::Slot)
            requires
                from.range().device() == b.view().host,
                s0.bytes.len() == s0.range.len(),
                k.binds(*u, args@, from.range(), s0.range),
            ensures
                k.runs(*u, from@, from.range(), B::slot(&d)),
                B::slot(&d).device == s0.device && B::slot(&d).range == s0.range && B::slot(
                    &d,
                ).holds is None && B::slot(&d).on == s0.on,
                B::slot(&d).bytes.len() == s0.bytes.len(),
            {
                let mut d = dst;
                k.run(b, u, &from, args, FillSlot::of(&mut d));
                d
            };
        proof {
            reveal(held_in);
        }
        let sent = Ghost(k.sent(*u, from.range(), s0.range));
        let ghost ran0 = self.ran@;
        let ghost log0 = self.log.entries();
        let r = run_host(&mut self.log, c.at, sent, c.dones, work);
        self.ran = Ghost(
            self.ran@.push(
                HostWorkEntry::Unit {
                    src: from.range()@,
                    from: from@,
                    dst: s0.range@,
                    after: B::slot(&r.1).bytes,
                },
            ),
        );
        proof {
            reveal(recorded);
            lemma_ran_matches_push(ran0, log0, self.ran@.last(), self.log.entries().last());
            lemma_slots_here_push(ran0, self.log.dev(), self.ran@.last());
            assert(self.ran@ == ran0.push(self.ran@.last()));
            assert(self.log.entries() == log0.push(self.log.entries().last()));
        }
        r
    }

    /// Logs that the host saw every part complete that it holds evidence for (`dones`). The note
    /// names no occurrence, runs no work and sends nothing to a device. It waits for nothing, and
    /// no later entry waits through it. What it gives is that the work it holds evidence for is in
    /// the trace and finished (`host_order_ok`'s second clause reads its `known`).
    pub fn saw(&mut self, dones: Tracked<Seq<&Done>>)
        requires
            old(self).wf(),
            forall|i: int|
                0 <= i < dones@.len() ==> (#[trigger] dones@[i]).sid() == old(self).sid(),
        ensures
            final(self).wf(),
            final(self).sid() == old(self).sid() && final(self).host() == old(self).host(),
            final(self).log() == old(self).log().push(final(self).log().last()),
            final(self).ran() == old(self).ran().push(HostWorkEntry::Saw),
            num_after(
                old(self).log(),
                held_known(Seq::empty(), dones@),
                entry_num(final(self).log().last()),
            ),
            final(self).log().last() == (Submission::Saw {
                refs: ISet::empty(),
                num: entry_num(final(self).log().last()),
                known: held_known(Seq::empty(), dones@),
            }),
    {
        proof {
            reveal(held_in);
        }
        let ghost ran0 = self.ran@;
        let ghost log0 = self.log.entries();
        record_saw(&mut self.log, dones);
        self.ran = Ghost(self.ran@.push(HostWorkEntry::Saw));
        proof {
            reveal(recorded);
            lemma_ran_matches_push(ran0, log0, self.ran@.last(), self.log.entries().last());
            lemma_slots_here_push(ran0, self.log.dev(), self.ran@.last());
            assert(self.ran@ == ran0.push(self.ran@.last()));
            assert(self.log.entries() == log0.push(self.log.entries().last()));
        }
    }

    /// The host's read of slot `src` (an emission's outbox), after the evidence `c.dones`, recorded
    /// in the host's log as occurrence `c.at` with the read unit's call (`read_sent`). Returns its
    /// `Done`, the slot's bytes, which name this read (`HostReadBytes::of`), and the slot,
    /// unchanged. The slot lies in this host's memory, which is one of the hosts that the handle
    /// `b` serves. The caller proves which slot of the host is read, since the call names no range.
    ///
    /// `Err`, with the slot alone: **an abort began before the read was over**
    /// (`DeviceStream::no_abort_yet`, asked after the copy). A device may have written the slot
    /// meanwhile, with bytes that nobody computed. So there is no `Done` and nobody gets the bytes;
    /// the log has the entry, since the copy was made.
    #[allow(clippy::type_complexity, reason = "the read's evidence with its bytes, or the slot alone")]
    #[allow(clippy::result_large_err, reason = "a refused read comes once, as the session ends")]
    pub fn run_host_read<B: Backend>(&mut self, b: &B, c: HostRead, src: B::Slot) -> (r: Result<
        (Tracked<Done>, (HostReadBytes, B::Slot)),
        (Fault, B::Slot),
    >)
        requires
            old(self).wf(),
            old(self).sid() == b.view().sid,
            B::slot(&src).on == (b.view().sid, b.view().device, b.view().number),
            B::slot(&src).range.device() == old(self).host(),
            b.view().hosts.contains(old(self).host()),
            forall|i: int|
                0 <= i < c.dones@.len() ==> (#[trigger] c.dones@[i]).sid() == old(self).sid(),
        ensures
            final(self).wf(),
            final(self).sid() == old(self).sid() && final(self).host() == old(self).host(),
            final(self).log() == old(self).log().push(final(self).log().last()),
            final(self).ran() == old(self).ran().push(
                HostWorkEntry::Read { src: B::slot(&src).range@, bytes: B::slot(&src).bytes },
            ),
            num_after(
                old(self).log(),
                held_known(Seq::empty(), c.dones@),
                entry_num(final(self).log().last()),
            ),
            final(self).log().last() == (Submission::Op {
                at: c.at@,
                num: entry_num(final(self).log().last()),
                stream: 0,
                sent: read_sent(c.code@),
                staged: None,
                waits: held_waits(Seq::empty(), c.dones@),
                known: held_known(Seq::empty(), c.dones@),
            }),
            r matches Ok((done, (bytes, slot))) ==> {
                &&& done@.tokens() == entry_dones(
                    old(self).sid(),
                    old(self).host(),
                    final(self).log().last(),
                )
                &&& bytes@ == B::slot(&src).bytes
                &&& bytes.of() == (ReadOf {
                    host_id: old(self).host(),
                    n: old(self).ran().len(),
                    at: c.at@,
                    src: B::slot(&src).range,
                })
                &&& bytes@ == final(self).ran()[old(self).ran().len() as int]->Read_bytes
                &&& B::slot(&slot) == B::slot(&src)
            },
            // The log's own words for the read's `Done`. It is a value in a proof and not evidence:
            // nobody holds it.
            r matches Err((_, slot)) ==> B::slot(&slot) == B::slot(&src) && exists|d: Done|
             #[trigger]
                d.tokens() == entry_dones(
                    old(self).sid(),
                    old(self).host(),
                    final(self).log().last(),
                ),
    {
        let ghost s0 = B::slot(&src);
        let work = move || -> (d: (Vec<u8>, B::Slot))
            ensures
                d.0@ == s0.bytes,
                B::slot(&d.1) == s0,
            {
                let v = B::slot_read(HostReadPermit::of::<B>(&src), &src);
                (v, src)
            };
        proof {
            reveal(held_in);
        }
        let sent = Ghost(read_sent(c.code@));
        let ghost ran0 = self.ran@;
        let ghost log0 = self.log.entries();
        let r = run_host(&mut self.log, c.at, sent, c.dones, work);
        self.ran = Ghost(self.ran@.push(HostWorkEntry::Read { src: s0.range@, bytes: r.1.0@ }));
        proof {
            reveal(recorded);
            lemma_ran_matches_push(ran0, log0, self.ran@.last(), self.log.entries().last());
            lemma_slots_here_push(ran0, self.log.dev(), self.ran@.last());
            assert(self.ran@ == ran0.push(self.ran@.last()));
            assert(self.log.entries() == log0.push(self.log.entries().last()));
        }
        let (done, (bytes, slot)) = r;
        if let Err(f) = b.no_abort_yet() {
            assert(done@.tokens() == entry_dones(
                old(self).sid(),
                old(self).host(),
                self.log().last(),
            ));
            return Err((f, slot));
        }
        let of = Ghost(ReadOf { host_id: self.host(), n: ran0.len(), at: c.at@, src: s0.range });
        Ok((done, (HostReadBytes { bytes, of }, slot)))
    }
}

} // verus!
