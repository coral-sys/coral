//! **The work list of a record**: every event of its plan at the record's arguments
//! (`record_works`), in the order of the plan's list. That list orders the events of each device or
//! host, and host events relative to all others. It states no order between two GPUs. One builder
//! makes the list of every record, the load record included. The plan's list says what each event
//! does (`events_of`), `plan_sources` says where it reads on the host, and `build_record_event`
//! makes the event. The rest comes from the session: for a host unit its number, its bytes and the
//! ranges that its kernel binds.
//!
//! The session gives the bytes by host buffer: a record's inbox; for the load record the tensors of
//! the weights (`CheckedLoadPlan::host_bytes`) and the zeros of the table blocks. A unit gets
//! exactly the bytes of the buffer at the range that its kernel reads, so two units that read one
//! range get the same bytes. The frame is the final one: the slots and outboxes (`lengths`) are
//! allocated before the list is made.
//!
//! A launch's entry is the same in every record except for its log owner, which is looked up in the
//! side indices. So verified startup makes what the entry needs once for each launch
//! (`keep_launches`), and a record's list borrows the launches from there. A copy whose addresses
//! are constants in the plan is kept too, and a record adds its two bases.
//!
//! A refusal has a name and the event's number. Refused are: whatever `build_record_event` refuses;
//! a host unit that the host does not list, or that reads an exit fact; a unit that does not bind
//! at the arguments; a source range that is not inside the given bytes.
use coral_runtime_runner::host_units::{HostUnits, HostWork};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::event_work::{maps_owner, work_right};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::run_order::plan_before;
use coral_runtime_runner::runner::event_work::{
    side_log_owner, build_record_event, SessionInput, SideIndices, WorkRefused,
};
use coral_runtime_runner::runner::copy_ranges::copy_ranges;
use coral_runtime_runner::runner::kept_copy::{resolve_fixed_copy, FixedCopy};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::kept_copy::copy_is;
use coral_runtime_runner::runner::plan_events::sources::{PlanSources, HostSource};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_events::{event_data, lemma_event_parts, owner_device_id};
use coral_runtime_runner::runner::plan_events::{
    Doing as PlanDoing, PlanEvent, PlanEvents, PlanOwner, UploadFrom,
};
use coral_runtime_runner::runner::record::runs_at::RunAt;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::work_list::{
    holds_unsliced_events, lemma_rest_entry, lemma_rest_len, lemma_rest_slice, lemma_slices_order,
};
use coral_runtime_runner::runner::record::work_list::WorkList;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::LogOwner;
use coral_runtime_runner::runner::record::{Doing, EventWork};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{LaunchData, PlanData};
use coral_plan_ir::data::{DeploymentData, FrameData};
use coral_plan_analysis::frame_sizes::frame_sizes;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::frame_sizes::{sizes_of, span_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::frame_args;
use coral_runtime_plugin::plugin::backend::{Backend, DevRange, HostKernel, PackIn, InvocationFrame};
use coral_runtime_plugin::plugin::resolve::base_in_order;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::resolve::bases_indexed;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::buffer_span;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Args, BufferId, DeviceId, ParamId};
use vstd::prelude::*;
use crate::session::homes::opened::AllocationSourceBytes;
use coral_runtime_plugin::plugin::host_sources::LiveHostSlice;

pub use refused::WorkListError;

verus! {

/// What an invocation is made of besides its arguments.
pub struct InvocationParts<'g, 'a> {
    /// The deployment.
    pub deployment: &'a DeploymentData,
    /// The plan.
    pub plan: usize,
    /// Its events.
    pub events: &'g PlanEvents,
    /// The launches among them, as verified startup kept them (`keep_launches`).
    pub launches: &'g [Option<KeptLaunch>],
    /// Where each event reads.
    pub read_sources: &'g PlanSources,
    /// The bytes of the host buffers that the host units read, by buffer.
    pub host_buffer_bytes: &'g [(u64, LiveHostSlice<'a>)],
    /// The record copies values for a later record or from an earlier one
    /// (`InvocationKind::Copies`). What it copies to the host stays in a host cache slot, and none
    /// of its own host reads takes it.
    pub copies: bool,
}

/// What the work list entry of a launch or of a plain copy needs and no record changes, found once
/// at verified startup.
pub struct KeptLaunch {
    /// The unit.
    unit: u32,
    /// The event within the unit's contract.
    local: u32,
    /// The owner by the plan's device id, from which the side indices give its log.
    owner: PlanOwner,
    /// The unit's contract, whose event `local` has the launches.
    contract: usize,
    /// For an upload or a read-back, its copy; `None` for a launch.
    copy: Option<FixedCopy>,
}

/// `l` is what is kept of event `p` of plan `q`. For a launch: its own numbers, owner and contract,
/// all in range. For an upload or a read-back: the copy that it is in every record, or nothing. For
/// any other event: nothing.
closed spec fn launch_kept(d: DeploymentData, q: int, p: PlanEvent, l: Option<KeptLaunch>) -> bool {
    match p.doing {
        PlanDoing::Launch { lo, hi } => {
            let u = d.plans@[q].units@[p.unit as int];
            let c = d.contracts@[u.contract.0 as int];
            &&& l matches Some(l) && l.unit as int == p.unit as int && l.local as int
                == p.local as int && l.owner == p.owner && l.contract as int == u.contract.0 as int
                && l.copy is None
            &&& p.unit < d.plans@[q].units@.len() && u.contract.0 < d.contracts@.len() && p.local
                < c.events@.len()
            &&& lo < hi
                <= c.events@[p.local as int].launches@.len()
            // A list may hold these launches as a slice, and the ghost entry of a replayed launch
            // is made from this fact alone.
            &&& exists|s: &[LaunchData]| #[trigger] s@ == c.events@[p.local as int].launches@
        },
        PlanDoing::Upload { .. } | PlanDoing::Read { .. } => l matches Some(l) ==> {
            &&& l.unit as int == p.unit as int && l.local as int == p.local as int && l.owner
                == p.owner
            &&& l.copy matches Some(k) && copy_is(
                event_data(d, q, p.unit as int, p.local as int),
                owner_device_id(p.owner),
                k,
            )
        },
        _ => l is None,
    }
}

/// **Entry `i` of `kept` is what is kept of event `i`** of plan `q`, whose events are `pe`. There
/// is one entry for each event.
pub closed spec fn launches_kept(
    d: DeploymentData,
    q: int,
    pe: Seq<PlanEvent>,
    kept: Seq<Option<KeptLaunch>>,
) -> bool {
    kept.len() == pe.len() && forall|i: int|
        0 <= i < pe.len() ==> launch_kept(d, q, #[trigger] pe[i], kept[i])
}

/// What is kept of event `p` of plan `q`. `None`: a number of the event is out of range.
fn keep_launch(d: &DeploymentData, q: usize, p: &PlanEvent) -> (r: Option<Option<KeptLaunch>>)
    requires
        q < d.plans@.len(),
    ensures
        r matches Some(l) ==> launch_kept(*d, q as int, *p, l),
{
    let (lo, hi) = match p.doing {
        PlanDoing::Launch { lo, hi } => (lo, hi),
        PlanDoing::Upload { .. } | PlanDoing::Read { .. } => return Some(keep_copied(d, q, p)),
        _ => return Some(None),
    };
    let units = &d.plans[q].units;
    if p.unit >= units.len() || p.unit > u32::MAX as usize || p.local > u32::MAX as usize {
        return None;
    }
    let c = units[p.unit].contract.0;
    if c >= d.contracts.len() as u64 {
        return None;
    }
    let events = &d.contracts[c as usize].events;
    if p.local >= events.len() {
        return None;
    }
    let launches = events[p.local].launches.as_slice();
    if lo >= hi || hi > launches.len() {
        return None;
    }
    assert(launches@ == events@[p.local as int].launches@);
    Some(
        Some(
            KeptLaunch {
                unit: p.unit as u32,
                local: p.local as u32,
                owner: p.owner,
                contract: c as usize,
                copy: None,
            },
        ),
    )
}

/// What is kept of the upload or read-back `p`. `None`: one of its numbers is out of range, or its
/// addresses depend on the record, so each record computes them.
fn keep_copied(d: &DeploymentData, q: usize, p: &PlanEvent) -> (l: Option<KeptLaunch>)
    requires
        q < d.plans@.len(),
        p.doing is Upload || p.doing is Read,
    ensures
        launch_kept(*d, q as int, *p, l),
{
    let units = &d.plans[q].units;
    if p.unit >= units.len() || p.unit > u32::MAX as usize || p.local > u32::MAX as usize {
        return None;
    }
    let c = units[p.unit].contract.0;
    if c >= d.contracts.len() as u64 {
        return None;
    }
    let events = &d.contracts[c as usize].events;
    if p.local >= events.len() {
        return None;
    }
    let dev = match p.owner {
        PlanOwner::Device(x) => x,
        PlanOwner::Host(x) => x,
    };
    let copy = resolve_fixed_copy(&events[p.local], dev)?;
    proof {
        lemma_event_parts(*d, q as int, p.unit as int, p.local as int, p.owner);
    }
    Some(
        KeptLaunch {
            unit: p.unit as u32,
            local: p.local as u32,
            owner: p.owner,
            contract: c as usize,
            copy: Some(copy),
        },
    )
}

/// **What verified startup keeps of the events of plan `q`**, by event. An `Err` is the number of
/// an event that has a number out of range.
pub fn keep_launches(d: &DeploymentData, q: usize, pe: &PlanEvents) -> (r: Result<
    Vec<Option<KeptLaunch>>,
    usize,
>)
    requires
        q < d.plans@.len(),
    ensures
        r matches Ok(kept) ==> launches_kept(*d, q as int, pe.events@, kept@),
{
    let mut kept: Vec<Option<KeptLaunch>> = Vec::with_capacity(pe.events.len());
    let mut i: usize = 0;
    while i < pe.events.len()
        invariant
            q < d.plans@.len(),
            i <= pe.events@.len(),
            kept@.len() == i,
            forall|j: int|
                0 <= j < i ==> launch_kept(*d, q as int, #[trigger] pe.events@[j], kept@[j]),
        decreases pe.events@.len() - i,
    {
        let p = &pe.events[i];
        match keep_launch(d, q, p) {
            Some(l) => kept.push(l),
            None => return Err(i),
        }
        i += 1;
    }
    Ok(kept)
}

/// `src` is inside the `whole` bytes at the start of host buffer `b` at the record's arguments, and
/// `from` are the bytes there.
// verus-lint: allow(bytes): the source is host bytes, as the host kernel's `runs` takes them
#[verifier::opaque]
pub open spec fn part_of(
    frame: InvocationFrame,
    b: u64,
    whole: Seq<u8>,
    src: DevRange,
    from: Seq<u8>,
) -> bool {
    let first = frame_args(frame).base[BufferId(b as nat)];
    let at = src.addr().offset - first.offset;
    &&& frame_args(frame).base.contains_key(BufferId(b as nat)) && src.addr().device == first.device
    &&& 0 <= at && at + src.len() <= whole.len()
    &&& from == whole.subrange(at, at + src.len())
}

/// Entry `n` is the first of `given` for host buffer `b`.
#[verifier::opaque]
pub open spec fn first_given(given: Seq<(u64, LiveHostSlice)>, b: u64, n: int) -> bool {
    0 <= n < given.len() && given[n].0 == b && forall|j: int|
        0 <= j < n ==> (#[trigger] given[j]).0 != b
}

/// `from` are the bytes given for host buffer `b` at the range `src` in it, and the address that
/// they were given under is the buffer's.
// verus-lint: allow(bytes): the source is host bytes, as the host kernel's `runs` takes them
#[verifier::opaque]
pub open spec fn given_at(
    given: Seq<(u64, LiveHostSlice)>,
    b: u64,
    frame: InvocationFrame,
    src: DevRange,
    from: Seq<u8>,
) -> bool {
    exists|n: int| #[trigger]
        first_given(given, b, n) && part_of(frame, b, given[n].1@, src, from)
            && given[n].1.range().addr() == frame_args(frame).base[BufferId(b as nat)]
}

/// `from` belongs to the session of one of the given slices.
#[verifier::opaque]
pub open spec fn of_given(given: Seq<(u64, LiveHostSlice)>, from: LiveHostSlice) -> bool {
    exists|n: int| 0 <= n < given.len() && (#[trigger] given[n]).1.sid() == from.sid()
}

/// What the session gives event `i` is right: for a host unit, the kernel's unit for it, which
/// binds at the ranges, and the bytes given for its source.
#[verifier::opaque]
pub open spec fn extra_right<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    hu: HostUnits<K::Unit>,
    x: InvocationParts,
    i: int,
    frame: InvocationFrame,
    e: SessionInput,
) -> bool {
    let s = x.read_sources.of@[i];
    match e {
        SessionInput::Nothing => s is Nothing && !(x.copies && x.events.events@[i].doing is Read),
        SessionInput::Slot { .. } => s is Nothing && x.events.events@[i].doing is Upload,
        // The slot is the one that the frame has for the event's host buffer.
        SessionInput::Kept { .. } => s is Nothing && x.copies,
        SessionInput::Host { unit, from, dst } => {
            let us = k.1;
            &&& unit < us.len() && hu.has(
                x.events.events@[i].unit as int,
                HostWork::Kernel(us[unit as int]),
            )
            &&& k.0.binds(us[unit as int], frame_args(frame), from.range(), dst)
            &&& s matches HostSource::Host { buffer } && given_at(
                x.host_buffer_bytes@,
                buffer,
                frame,
                from.range(),
                from@,
            )
            &&& of_given(x.host_buffer_bytes@, from)
        },
    }
}

/// The slot in `e`, if it names one, is the one filled by the earlier item that feeds upload `i`.
#[verifier::opaque]
pub open spec fn slot_right(
    x: InvocationParts,
    i: int,
    ws: Seq<EventWork>,
    e: SessionInput,
) -> bool {
    e matches SessionInput::Slot { from } ==> x.events.events@[i].doing matches PlanDoing::Upload {
        from: UploadFrom::Unit { event },
        ..
    } && event < i && i <= ws.len() && (ws[event as int].work matches Doing::Host { dst, .. } && dst
        == from)
}

/// Item `i` of the list `ws` is event `i` of the plan at the record's arguments, with the right
/// slot or source.
#[verifier::opaque]
pub open spec fn item_right<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    hu: HostUnits<K::Unit>,
    x: InvocationParts,
    i: int,
    at: (InvocationFrame, SideIndices),
    ws: Seq<EventWork>,
) -> bool {
    exists|e: SessionInput| #[trigger]
        work_right(*x.deployment, x.plan as int, x.events.events@, i, (at.0, at.1, e), ws[i])
            && extra_right::<B, K>(k, hu, x, i, at.0, e) && slot_right(x, i, ws, e)
}

/// **The list is the plan's events, one entry each, in order.**
#[verifier::opaque]
pub open spec fn works_right<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    hu: HostUnits<K::Unit>,
    x: InvocationParts,
    at: (InvocationFrame, SideIndices),
    ws: Seq<EventWork>,
) -> bool {
    ws.len() == x.events.events@.len() && forall|i: int|
        0 <= i < ws.len() ==> #[trigger] item_right::<B, K>(k, hu, x, i, at, ws)
}

/// **A wrong entry inside a slice is refused**, although no compiled code reads it: one of another
/// unit, or one whose launches are not those of its event in the plan.
proof fn lemma_wrong_entry_refused<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    hu: HostUnits<K::Unit>,
    x: InvocationParts,
    at: (InvocationFrame, SideIndices),
    ws: Seq<EventWork>,
    i: int,
)
    requires
        0 <= i < x.events.events@.len() && x.events.events@[i].doing is Launch,
        ({
            let p = x.events.events@[i];
            ws[i].unit as int != p.unit as int || (ws[i].work matches Doing::Launch(ls) && ls@
                != event_data(
                *x.deployment,
                x.plan as int,
                p.unit as int,
                p.local as int,
            ).launches@)
        }),
    ensures
        !works_right::<B, K>(k, hu, x, at, ws),
{
    if works_right::<B, K>(k, hu, x, at, ws) {
        reveal(works_right);
        assert(item_right::<B, K>(k, hu, x, i, at, ws));
        reveal(item_right);
        reveal(work_right);
    }
}

/// **The slices `at` may be left out of the entries**: they are in order and hold only launches,
/// each in the log of its slice.
#[verifier::opaque]
pub open spec fn may_skip(x: InvocationParts, indices: SideIndices, at: Seq<RunAt>) -> bool {
    let pe = x.events.events@;
    &&& forall|n: int| 0 <= n < at.len() ==> (#[trigger] at[n]).lo < at[n].hi <= pe.len()
    &&& forall|n: int| 0 <= n && n + 1 < at.len() ==> (#[trigger] at[n]).hi <= at[n + 1].lo
    &&& forall|n: int, i: int|
        0 <= n < at.len() && at[n].lo <= i < at[n].hi ==> (#[trigger] pe[i]).doing is Launch
            && x.read_sources.of@[i] is Nothing && maps_owner(
            indices,
            pe[i].owner,
            LogOwner::Device((#[trigger] at[n]).dev),
        )
}

/// Each buffer given is one of frame `f`, and no more bytes are given for it than it has at the
/// integer arguments `ints`.
#[verifier::opaque]
pub open spec fn given_fits(
    f: FrameData,
    ints: IMap<ParamId, int>,
    given: Seq<(u64, AllocationSourceBytes)>,
) -> bool {
    forall|n: int, args: Args|
        #![trigger given[n], buffer_span(args, f.den(), f.buffers@[given[n].0 as int].den())]
        0 <= n < given.len() && args.ints == ints ==> given[n].0 < f.buffers@.len() && (buffer_span(
            args,
            f.den(),
            f.buffers@[given[n].0 as int].den(),
        ) matches Some((lo, hi)) && given[n].1@.len() <= hi - lo)
}

/// The number of bytes of a source.
fn source_len(b: &AllocationSourceBytes<'_>) -> (n: usize)
    ensures
        n == b@.len(),
{
    match b {
        AllocationSourceBytes::Inbox(b) => b.len(),
        AllocationSourceBytes::Weight(t) => t.bytes().len(),
    }
}

/// Decides `given_fits`, before the bytes get their addresses. An `Err` is the index of an entry
/// that is longer than its buffer or names none. The path's load calls it for the weights, once.
pub fn check_given(f: &FrameData, ints: &[i64], given: &[(u64, AllocationSourceBytes<'_>)]) -> (r:
    Result<(), usize>)
    ensures
        r is Ok ==> given_fits(*f, ints_den(ints@), given@),
{
    let s = match frame_sizes(f, ints) {
        Ok(s) => s,
        Err(_) => return Err(0),
    };
    let mut n: usize = 0;
    while n < given.len()
        invariant
            n <= given@.len(),
            forall|args: Args| args.ints == ints_den(ints@) ==> #[trigger] sizes_of(*f, args, s),
            forall|i: int|
                0 <= i < n ==> (#[trigger] given@[i]).0 < s.spans@.len() && given@[i].1@.len()
                    <= s.spans@[given@[i].0 as int].1 - s.spans@[given@[i].0 as int].0,
        decreases given@.len() - n,
    {
        let b = given[n].0;
        if b >= s.spans.len() as u64 {
            return Err(n);
        }
        let (lo, hi) = s.spans[b as usize];
        if lo < 0 || hi < lo {
            return Err(n);
        }
        let long = source_len(&given[n].1) as u64 > (hi - lo) as u64;
        if long {
            return Err(n);
        }
        n += 1;
    }
    proof {
        reveal(given_fits);
        assert forall|i: int, args: Args|
            #![trigger given@[i], buffer_span(args, f.den(), f.buffers@[given@[i].0 as int].den())]
            0 <= i < given@.len() && args.ints == ints_den(ints@) implies given@[i].0
            < f.buffers@.len() && (buffer_span(
            args,
            f.den(),
            f.buffers@[given@[i].0 as int].den(),
        ) matches Some((lo, hi)) && given@[i].1@.len() <= hi - lo) by {
            assert(sizes_of(*f, args, s));
            reveal(sizes_of);
            assert(span_ok(*f, args, s, given@[i].0 as int));
        }
    }
    Ok(())
}

/// The given bytes at `src`, a range in host buffer `b`.
fn bytes_at<'a>(
    given: &[(u64, LiveHostSlice<'a>)],
    b: u64,
    frame: &InvocationFrame,
    src: &DevRange,
) -> (r: Option<LiveHostSlice<'a>>)
    requires
        bases_indexed(frame.bases@),
    ensures
        r matches Some(from) ==> from.range() == *src && given_at(given@, b, *frame, *src, from@)
            && of_given(given@, from),
{
    proof {
        reveal(given_at);
        reveal(first_given);
        reveal(part_of);
    }
    let (device, first) = base_in_order(frame.bases.as_slice(), b)?;
    if src.device_id() != device || src.base_addr() < first {
        return None;
    }
    let at = src.base_addr() - first;
    let ghost start = frame_args(*frame).base[BufferId(b as nat)];
    assert(frame_args(*frame).base.contains_key(BufferId(b as nat)) && start.device
        == src.addr().device && src.addr().offset - start.offset == at);
    let mut i: usize = 0;
    while i < given.len()
        invariant
            i <= given@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] given@[j]).0 != b,
            frame_args(*frame).base.contains_key(BufferId(b as nat)),
            start == frame_args(*frame).base[BufferId(b as nat)],
            start.device == src.addr().device && src.addr().offset - start.offset == at,
            src.device() == DeviceId(device as nat) && src.base() == first + at,
        decreases given@.len() - i,
    {
        if given[i].0 == b {
            let whole: LiveHostSlice<'a> = given[i].1;
            // The address that the bytes were given under is the buffer's in the record's
            // arguments.
            let named = whole.at();
            if named.device_id() != device || named.base_addr() != first {
                return None;
            }
            let n = whole.bytes().len() as u64;
            if at > n || src.length() > n - at {
                return None;
            }
            let from = whole.part(at as usize, src.length() as usize)?;
            proof {
                reveal(first_given);
                reveal(part_of);
                reveal(given_at);
                assert(first_given(given@, b, i as int));
                from.range().lemma_ext(*src);
                assert(from@ =~= given@[i as int].1@.subrange(at as int, at + src.len()));
                assert(part_of(*frame, b, given@[i as int].1@, *src, from@));
                reveal(of_given);
                assert(given@[i as int].1.sid() == from.sid());
                assert(given@[i as int].1.range().addr() == start);
            }
            return Some(from);
        }
        i += 1;
    }
    None
}

/// What host unit event `i` needs: its kernel's unit, the ranges it binds and the bytes of its
/// source, in host buffer `b`.
fn host_extra<'a, B: Backend, K: HostKernel<B>>(
    k: (&K, &[K::Unit]),
    hu: &HostUnits<K::Unit>,
    x: &InvocationParts<'_, 'a>,
    i: usize,
    b: u64,
    frame: &InvocationFrame,
) -> (r: Result<SessionInput<'a>, WorkListError>)
    requires
        i < x.events.events@.len() == x.read_sources.of@.len(),
        hu.listed_in(k.1@),
        x.read_sources.of@[i as int] == (HostSource::Host { buffer: b }),
        bases_indexed(frame.bases@),
    ensures
        r matches Ok(e) ==> extra_right::<B, K>((*k.0, k.1@), *hu, *x, i as int, *frame, e),
{
    proof {
        reveal(extra_right);
    }
    let unit = match hu.work(x.events.events[i].unit) {
        Some(HostWork::Kernel(n)) => n,
        _ => return Err(WorkListError::NoKernelUnit),
    };
    proof {
        reveal(HostUnits::listed_in);
        assert(k.1@[unit as int] == hu.kernel_units()[unit - hu.first()]);
    }
    let (src, dst) = match k.0.bind(&k.1[unit], frame) {
        Some(r) => r,
        None => return Err(WorkListError::NotBound),
    };
    match bytes_at(x.host_buffer_bytes, b, frame, &src) {
        Some(from) => Ok(SessionInput::Host { unit, from, dst }),
        None => Err(WorkListError::NoBytes),
    }
}

/// The entry of event `i` among those in the list, if it has one. It is called for the event that
/// fills an upload, which is just before the upload.
fn held_entry<'k, 'a>(ws: &'k WorkList<'a>, i: usize, at: Ghost<Seq<RunAt>>) -> (r: Option<
    &'k EventWork<'a>,
>)
    requires
        holds_unsliced_events(*ws, at@),
    ensures
        r matches Some(w) ==> i < ws@.len() && *w == ws@[i as int],
        // `None` means that the list holds no such entry: there is no such event yet, or it is a
        // launch.
        r is None ==> i >= ws@.len() || ws@[i as int].work is Launch,
{
    let own = ws.own();
    let mut j = own.len();
    while j > 0
        invariant
            own@ == ws.spec_unsliced_entries() && holds_unsliced_events(*ws, at@) && j
                <= own@.len(),
            forall|a: int| j <= a < own@.len() ==> (#[trigger] own@[a]).0 != i,
        decreases j,
    {
        j -= 1;
        if own[j].0 == i {
            proof {
                lemma_rest_entry(*ws, at@, j as int);
            }
            return Some(&own[j].1);
        }
    }
    proof {
        if i < ws@.len() {
            lemma_rest_slice(*ws, at@, i as int);
        }
    }
    None
}

/// What event `i`, the next one, needs from the session. `ws` has the items before it. `ws.1` are
/// the slices left out so far.
fn extra_of<'a, B: Backend, K: HostKernel<B>>(
    k: (&K, &[K::Unit]),
    hu: &HostUnits<K::Unit>,
    x: &InvocationParts<'_, 'a>,
    ws: (&WorkList<'a>, Ghost<Seq<RunAt>>),
    frame: &InvocationFrame,
) -> (r: Result<SessionInput<'a>, WorkListError>)
    requires
        ws.0@.len() < x.events.events@.len() == x.read_sources.of@.len(),
        holds_unsliced_events(*ws.0, ws.1@),
        hu.listed_in(k.1@),
        bases_indexed(frame.bases@),
    ensures
        r matches Ok(e) ==> extra_right::<B, K>(
            (*k.0, k.1@),
            *hu,
            *x,
            ws.0@.len() as int,
            *frame,
            e,
        ) && slot_right(*x, ws.0@.len() as int, ws.0@, e),
{
    let i = ws.0.len();
    proof {
        lemma_rest_len(*ws.0, ws.1@);
        reveal(extra_right);
        reveal(slot_right);
    }
    match x.read_sources.of[i] {
        HostSource::Nothing => match x.events.events[i].doing {
            PlanDoing::Upload { from: UploadFrom::Unit { event }, .. } => {
                match held_entry(ws.0, event, ws.1) {
                    Some(EventWork { work: Doing::Host { dst, .. }, .. }) => Ok(
                        SessionInput::Slot { from: *dst },
                    ),
                    _ => Err(WorkListError::NoSlot),
                }
            },
            // A copy's read-back has its host cache slot from `kept_extra` or `moved_extra`, never
            // from here.
            PlanDoing::Read { .. } if x.copies => Err(WorkListError::NoSlot),
            _ => Ok(SessionInput::Nothing),
        },
        HostSource::Host { buffer } => host_extra::<B, K>(k, hu, x, i, buffer, frame),
    }
}

/// The entry of launch event `i`, from what verified startup kept of it: its log owner comes from
/// the side indices, and its launches are the plan's own.
fn kept_work<'a>(
    x: &InvocationParts<'_, 'a>,
    i: usize,
    l: &KeptLaunch,
    at: (&InvocationFrame, &SideIndices),
) -> (r: Result<EventWork<'a>, WorkListError>)
    requires
        i < x.events.events@.len(),
        launch_kept(*x.deployment, x.plan as int, x.events.events@[i as int], Some(*l)),
        l.copy is None,
    ensures
        r matches Ok(w) ==> work_right(
            *x.deployment,
            x.plan as int,
            x.events.events@,
            i as int,
            (*at.0, *at.1, SessionInput::Nothing),
            w,
        ),
{
    let owner = match side_log_owner(at.1, l.owner) {
        Some(owner) => owner,
        None => return Err(WorkListError::EventRefused(WorkRefused::IdNotMapped)),
    };
    let d: &'a DeploymentData = x.deployment;
    let e = &d.contracts[l.contract].events[l.local as usize];
    proof {
        let p = x.events.events@[i as int];
        lemma_event_parts(*x.deployment, x.plan as int, p.unit as int, p.local as int, p.owner);
        assert(*e == event_data(*x.deployment, x.plan as int, p.unit as int, p.local as int));
        reveal(work_right);
    }
    Ok(
        EventWork {
            unit: l.unit,
            local: l.local,
            owner,
            work: Doing::Launch(e.launches.as_slice()),
            after: Ghost(
                plan_before(x.deployment.den(), x.plan as nat, l.unit as int, l.local as int),
            ),
        },
    )
}

/// The host cache slot of event `i` of a record that copies: the range that the frame gives the
/// event's host buffer. It is the destination of a copy to the host and the source of one from it.
fn kept_extra<'a>(
    x: &InvocationParts<'_, 'a>,
    i: usize,
    k: &FixedCopy,
    frame: &InvocationFrame,
) -> (r: Result<SessionInput<'a>, WorkListError>)
    requires
        i < x.events.events@.len(),
        bases_indexed(frame.bases@),
    ensures
        r matches Ok(e) ==> e is Kept,
{
    let (src, dst) = match k.at(frame) {
        Some(x) => x,
        None => return Err(WorkListError::EventRefused(WorkRefused::NoRanges)),
    };
    Ok(
        SessionInput::Kept {
            at: match x.events.events[i].doing {
                PlanDoing::Read { .. } => dst,
                _ => src,
            },
        },
    )
}

/// The same for a copy whose addresses depend on a number of the record, such as a page's index, so
/// that verified startup kept nothing of it. The ranges are those of its launch at the record's
/// frame.
fn moved_extra<'a>(x: &InvocationParts<'_, 'a>, i: usize, frame: &InvocationFrame) -> (r: Result<
    SessionInput<'a>,
    WorkListError,
>)
    requires
        i < x.events.events@.len() && x.plan < x.deployment.plans@.len(),
    ensures
        r matches Ok(e) ==> e is Kept,
{
    let p = &x.events.events[i];
    let units = &x.deployment.plans[x.plan].units;
    if p.unit >= units.len() {
        return Err(WorkListError::EventRefused(WorkRefused::OutOfRange));
    }
    let c = units[p.unit].contract.0;
    if c >= x.deployment.contracts.len() as u64 || p.local
        >= x.deployment.contracts[c as usize].events.len() {
        return Err(WorkListError::EventRefused(WorkRefused::OutOfRange));
    }
    let dev = match p.owner {
        PlanOwner::Device(g) => g,
        PlanOwner::Host(_) => return Err(WorkListError::EventRefused(WorkRefused::IdNotMapped)),
    };
    let pack = PackIn {
        launches: x.deployment.contracts[c as usize].events[p.local].launches.as_slice(),
        frame,
    };
    let (src, dst) = match copy_ranges(&pack, dev) {
        Some(x) => x,
        None => return Err(WorkListError::EventRefused(WorkRefused::NoRanges)),
    };
    Ok(
        SessionInput::Kept {
            at: match p.doing {
                PlanDoing::Read { .. } => dst,
                _ => src,
            },
        },
    )
}

/// The entry of event `i`, an upload or a read-back, from the copy `k` that verified startup kept
/// of it. `e`: the slot that an upload reads (`extra_of`), or the host cache slot of a copy
/// (`kept_extra`).
fn copied_work<'a>(
    x: &InvocationParts<'_, 'a>,
    i: usize,
    l: &KeptLaunch,
    k: &FixedCopy,
    at: (&InvocationFrame, &SideIndices),
    e: SessionInput<'a>,
) -> (r: Result<EventWork<'a>, WorkListError>)
    requires
        i < x.events.events@.len(),
        launch_kept(*x.deployment, x.plan as int, x.events.events@[i as int], Some(*l)),
        l.copy == Some(*k),
        bases_indexed(at.0.bases@),
    ensures
        r matches Ok(w) ==> work_right(
            *x.deployment,
            x.plan as int,
            x.events.events@,
            i as int,
            (*at.0, *at.1, e),
            w,
        ),
{
    let owner = match side_log_owner(at.1, l.owner) {
        Some(owner) => owner,
        None => return Err(WorkListError::EventRefused(WorkRefused::IdNotMapped)),
    };
    let (src, dst) = match k.at(at.0) {
        Some(x) => x,
        None => return Err(WorkListError::EventRefused(WorkRefused::NoRanges)),
    };
    let work = match x.events.events[i].doing {
        PlanDoing::Upload { from: UploadFrom::Unit { event }, .. } => {
            let slot = match e {
                SessionInput::Slot { from } => from,
                _ => return Err(WorkListError::EventRefused(WorkRefused::WrongExtra)),
            };
            if !src.same(&slot) {
                return Err(WorkListError::EventRefused(WorkRefused::OtherSlot));
            }
            Doing::Upload { dst, fill: event }
        },
        PlanDoing::Upload { from: UploadFrom::Nothing, .. } => match e {
            SessionInput::Kept { at } if src.same(&at) => Doing::RestoreCopy { src, dst },
            SessionInput::Kept { .. } => return Err(
                WorkListError::EventRefused(WorkRefused::OtherSlot),
            ),
            _ => return Err(WorkListError::EventRefused(WorkRefused::Unpaired)),
        },
        PlanDoing::Read { .. } => match e {
            SessionInput::Kept { at } if dst.same(&at) => Doing::Keep { src, dst },
            SessionInput::Kept { .. } => return Err(
                WorkListError::EventRefused(WorkRefused::OtherSlot),
            ),
            _ => Doing::Read { src, dst },
        },
        _ => return Err(WorkListError::EventRefused(WorkRefused::Unpaired)),
    };
    proof {
        reveal(copy_is);
        reveal(work_right);
    }
    Ok(
        EventWork {
            unit: l.unit,
            local: l.local,
            owner,
            work,
            after: Ghost(
                plan_before(x.deployment.den(), x.plan as nat, l.unit as int, l.local as int),
            ),
        },
    )
}

/// The entry of the event after those of `ws`, and what it took from the session. A launch or a
/// copy is made from what verified startup kept of it, and any other event at the record's frame.
#[allow(clippy::type_complexity, reason = "the entry with its ghost witness")]
fn next_item<'a, B: Backend, K: HostKernel<B>>(
    k: (&K, &[K::Unit]),
    hu: &HostUnits<K::Unit>,
    x: &InvocationParts<'_, 'a>,
    ws: (&WorkList<'a>, Ghost<Seq<RunAt>>),
    at: (&InvocationFrame, &SideIndices),
) -> (r: Result<(EventWork<'a>, Ghost<SessionInput<'a>>), WorkListError>)
    requires
        x.plan < x.deployment.plans@.len(),
        ws.0@.len() < x.events.events@.len() == x.read_sources.of@.len(),
        holds_unsliced_events(*ws.0, ws.1@),
        launches_kept(*x.deployment, x.plan as int, x.events.events@, x.launches@),
        hu.listed_in(k.1@),
        bases_indexed(at.0.bases@),
    ensures
        r matches Ok(o) ==> work_right(
            *x.deployment,
            x.plan as int,
            x.events.events@,
            ws.0@.len() as int,
            (*at.0, *at.1, o.1@),
            o.0,
        ) && extra_right::<B, K>((*k.0, k.1@), *hu, *x, ws.0@.len() as int, *at.0, o.1@)
            && slot_right(*x, ws.0@.len() as int, ws.0@, o.1@),
{
    let i = ws.0.len();
    proof {
        lemma_rest_len(*ws.0, ws.1@);
    }
    assert(launch_kept(
        *x.deployment,
        x.plan as int,
        x.events.events@[i as int],
        x.launches@[i as int],
    ));
    if let (Some(l), HostSource::Nothing) = (&x.launches[i], &x.read_sources.of[i]) {
        if let Some(copy) = &l.copy {
            let e = if x.copies {
                kept_extra(x, i, copy, at.0)?
            } else {
                extra_of::<B, K>(k, hu, x, ws, at.0)?
            };
            proof {
                reveal(extra_right);
                reveal(slot_right);
            }
            let w = copied_work(x, i, l, copy, at, e)?;
            return Ok((w, Ghost(e)));
        }
        proof {
            reveal(extra_right);
            reveal(slot_right);
        }
        let w = kept_work(x, i, l, at)?;
        return Ok((w, Ghost(SessionInput::Nothing)));
    }
    // A copy between the GPU and a host cache slot, in a record that copies.

    let with_host_cache = x.copies && matches!(x.read_sources.of[i], HostSource::Nothing)
        && matches!(x.events.events[i].doing, PlanDoing::Read { .. } | PlanDoing::Upload { .. });
    let e = if with_host_cache {
        let e = moved_extra(x, i, at.0)?;
        proof {
            reveal(extra_right);
            reveal(slot_right);
        }
        e
    } else {
        extra_of::<B, K>(k, hu, x, ws, at.0)?
    };
    match build_record_event(x.deployment, x.plan, x.events, i, (at.0, at.1, e)) {
        Ok(w) => Ok((w, Ghost(e))),
        Err(why) => Err(WorkListError::EventRefused(why)),
    }
}

/// Adding one item: it is right, and those before it stay right.
proof fn lemma_one_item<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    hu: HostUnits<K::Unit>,
    x: InvocationParts,
    at: (InvocationFrame, SideIndices),
    a: Seq<EventWork>,
    b: Seq<EventWork>,
    e: SessionInput,
)
    requires
        b.len() == a.len() + 1 && b.drop_last() == a,
        work_right(
            *x.deployment,
            x.plan as int,
            x.events.events@,
            a.len() as int,
            (at.0, at.1, e),
            b.last(),
        ),
        extra_right::<B, K>(k, hu, x, a.len() as int, at.0, e),
        slot_right(x, a.len() as int, a, e),
        forall|j: int| 0 <= j < a.len() ==> #[trigger] item_right::<B, K>(k, hu, x, j, at, a),
    ensures
        forall|j: int| 0 <= j < b.len() ==> #[trigger] item_right::<B, K>(k, hu, x, j, at, b),
{
    reveal(item_right);
    reveal(slot_right);
    assert(forall|j: int| 0 <= j < a.len() ==> b[j] == #[trigger] a[j]);
    assert forall|j: int| 0 <= j < b.len() implies #[trigger] item_right::<B, K>(
        k,
        hu,
        x,
        j,
        at,
        b,
    ) by {
        if j < a.len() {
            assert(item_right::<B, K>(k, hu, x, j, at, a));
            let e0 = choose|e0: SessionInput| #[trigger]
                work_right(
                    *x.deployment,
                    x.plan as int,
                    x.events.events@,
                    j,
                    (at.0, at.1, e0),
                    a[j],
                ) && extra_right::<B, K>(k, hu, x, j, at.0, e0) && slot_right(x, j, a, e0);
            assert(b[j] == a[j]);
            assert(slot_right(x, j, b, e0));
            assert(work_right(
                *x.deployment,
                x.plan as int,
                x.events.events@,
                j,
                (at.0, at.1, e0),
                b[j],
            ));
        } else {
            assert(slot_right(x, j, b, e));
            assert(work_right(
                *x.deployment,
                x.plan as int,
                x.events.events@,
                j,
                (at.0, at.1, e),
                b[j],
            ));
        }
    }
}

/// The entry of event `i` of slice `n`, a launch, from what verified startup kept of it.
proof fn lemma_skipped_entry<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    hu: HostUnits<K::Unit>,
    x: InvocationParts<'_, 'a>,
    at: (InvocationFrame, SideIndices),
    skip: Seq<RunAt>,
    n: int,
    i: int,
) -> (w: EventWork<'a>)
    requires
        may_skip(x, at.1, skip) && 0 <= n < skip.len() && skip[n].lo <= i < skip[n].hi,
        launches_kept(*x.deployment, x.plan as int, x.events.events@, x.launches@),
    ensures
        w.work is Launch,
        work_right(
            *x.deployment,
            x.plan as int,
            x.events.events@,
            i,
            (at.0, at.1, SessionInput::Nothing),
            w,
        ),
        extra_right::<B, K>(k, hu, x, i, at.0, SessionInput::Nothing),
{
    reveal(may_skip);
    let (d, q, pe) = (*x.deployment, x.plan as int, x.events.events@);
    let p = pe[i];
    assert(skip[n].hi <= pe.len());
    assert(p.doing is Launch && x.read_sources.of@[i] is Nothing && maps_owner(
        at.1,
        p.owner,
        LogOwner::Device(skip[n].dev),
    ));
    assert(launch_kept(d, q, pe[i], x.launches@[i]));
    let c = d.contracts@[d.plans@[q].units@[p.unit as int].contract.0 as int];
    let s = choose|s: &[LaunchData]| #[trigger] s@ == c.events@[p.local as int].launches@;
    let w = EventWork {
        unit: p.unit as u32,
        local: p.local as u32,
        owner: LogOwner::Device(skip[n].dev),
        work: Doing::Launch(s),
        after: Ghost(plan_before(d.den(), q as nat, p.unit as int, p.local as int)),
    };
    lemma_event_parts(d, q, p.unit as int, p.local as int, p.owner);
    assert(c.events@[p.local as int] == event_data(d, q, p.unit as int, p.local as int));
    reveal(work_right);
    reveal(extra_right);
    w
}

/// **The entries of a slice that was left out**, which only the statement reads: each of the first
/// `of.2` events of slice `of.1` has the right entry, after a list `ws` of the events before the
/// slice.
proof fn lemma_skipped<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    hu: HostUnits<K::Unit>,
    x: InvocationParts<'_, 'a>,
    at: (InvocationFrame, SideIndices),
    of: (Seq<RunAt>, int, nat),
    ws: Seq<EventWork<'a>>,
) -> (es: Seq<EventWork<'a>>)
    requires
        may_skip(x, at.1, of.0) && 0 <= of.1 < of.0.len() && ws.len() == of.0[of.1].lo && of.2
            <= of.0[of.1].hi - of.0[of.1].lo,
        launches_kept(*x.deployment, x.plan as int, x.events.events@, x.launches@),
        forall|j: int| 0 <= j < ws.len() ==> #[trigger] item_right::<B, K>(k, hu, x, j, at, ws),
    ensures
        es.len() == of.2,
        forall|j: int| 0 <= j < of.2 ==> (#[trigger] es[j]).work is Launch,
        forall|j: int|
            0 <= j < ws.len() + of.2 ==> #[trigger] item_right::<B, K>(k, hu, x, j, at, ws + es),
    decreases of.2,
{
    let (skip, n, m) = of;
    if m == 0 {
        let es: Seq<EventWork<'a>> = Seq::empty();
        assert(ws + es =~= ws);
        es
    } else {
        let es = lemma_skipped::<B, K>(k, hu, x, at, (skip, n, (m - 1) as nat), ws);
        let w = lemma_skipped_entry::<B, K>(k, hu, x, at, skip, n, ws.len() + m - 1);
        let (a, b) = (ws + es, ws + es.push(w));
        assert(b.drop_last() =~= a && b.last() == w);
        assert(slot_right(x, a.len() as int, a, SessionInput::Nothing)) by {
            reveal(slot_right);
        }
        lemma_one_item::<B, K>(k, hu, x, at, a, b, SessionInput::Nothing);
        es.push(w)
    }
}

/// **The list as far as it is made**: `ws` holds the plan's first events, each right, and the
/// slices before `n` are those left out. `of`: the record's parts, its frame with the side indices,
/// and the slices.
#[verifier::opaque]
spec fn made_upto<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    hu: HostUnits<K::Unit>,
    of: (InvocationParts, (InvocationFrame, SideIndices), Seq<RunAt>),
    ws: WorkList,
    n: int,
) -> bool {
    &&& 0 <= n <= of.2.len() && ws@.len() <= of.0.events.events@.len()
    &&& holds_unsliced_events(ws, of.2.take(n))
    &&& forall|m: int| n <= m < of.2.len() ==> ws@.len() <= (#[trigger] of.2[m]).lo
    &&& forall|j: int|
        0 <= j < ws@.len() ==> #[trigger] item_right::<B, K>(k, hu, of.0, j, of.1, ws@)
}

/// What the loop of `record_works` needs from `made_upto`.
proof fn lemma_upto_reads<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    hu: HostUnits<K::Unit>,
    of: (InvocationParts, (InvocationFrame, SideIndices), Seq<RunAt>),
    ws: WorkList,
    n: int,
)
    requires
        made_upto::<B, K>(k, hu, of, ws, n),
    ensures
        0 <= n <= of.2.len() && ws@.len() <= of.0.events.events@.len() && ws.spec_stored_len()
            == ws@.len(),
        holds_unsliced_events(ws, of.2.take(n)),
{
    reveal(made_upto);
    lemma_rest_len(ws, of.2.take(n));
}

/// `made_upto` holds before any entry is made.
proof fn lemma_upto_start<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    hu: HostUnits<K::Unit>,
    of: (InvocationParts, (InvocationFrame, SideIndices), Seq<RunAt>),
    ws: WorkList,
)
    requires
        ws@.len() == 0 && holds_unsliced_events(ws, Seq::empty()),
    ensures
        made_upto::<B, K>(k, hu, of, ws, 0),
{
    reveal(made_upto);
    assert(of.2.take(0) =~= Seq::empty());
}

/// **Slice `n` starts at the next event**, and these are its entries.
proof fn lemma_upto_slice<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    hu: HostUnits<K::Unit>,
    of: (InvocationParts<'_, 'a>, (InvocationFrame, SideIndices), Seq<RunAt>),
    ws: WorkList<'a>,
    n: int,
) -> (es: Seq<EventWork<'a>>)
    requires
        made_upto::<B, K>(k, hu, of, ws, n),
        may_skip(of.0, of.1.1, of.2) && launches_kept(
            *of.0.deployment,
            of.0.plan as int,
            of.0.events.events@,
            of.0.launches@,
        ),
        n < of.2.len() && of.2[n].lo == ws@.len(),
    ensures
        of.2[n].lo < of.2[n].hi && es.len() == of.2[n].hi - of.2[n].lo,
        forall|j: int| 0 <= j < es.len() ==> (#[trigger] es[j]).work is Launch,
        entries_right::<B, K>(k, hu, of, ws@ + es),
{
    reveal(made_upto);
    assert(of.2[n].lo < of.2[n].hi) by {
        reveal(may_skip);
    }
    let es = lemma_skipped::<B, K>(
        k,
        hu,
        of.0,
        of.1,
        (of.2, n, (of.2[n].hi - of.2[n].lo) as nat),
        ws@,
    );
    reveal(entries_right);
    es
}

/// Each entry of `ws` is right.
#[verifier::opaque]
spec fn entries_right<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    hu: HostUnits<K::Unit>,
    of: (InvocationParts, (InvocationFrame, SideIndices), Seq<RunAt>),
    ws: Seq<EventWork>,
) -> bool {
    forall|j: int| 0 <= j < ws.len() ==> #[trigger] item_right::<B, K>(k, hu, of.0, j, of.1, ws)
}

/// Slice `n` was left out of `ws.0`, which gave `ws.1`.
proof fn lemma_upto_skip<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    hu: HostUnits<K::Unit>,
    of: (InvocationParts, (InvocationFrame, SideIndices), Seq<RunAt>),
    ws: (WorkList, WorkList),
    n: int,
)
    requires
        made_upto::<B, K>(k, hu, of, ws.0, n),
        may_skip(of.0, of.1.1, of.2) && n < of.2.len(),
        entries_right::<B, K>(k, hu, of, ws.1@),
        ws.1@.len() == of.2[n].hi && holds_unsliced_events(ws.1, of.2.take(n).push(of.2[n])),
    ensures
        made_upto::<B, K>(k, hu, of, ws.1, n + 1),
{
    reveal(made_upto);
    reveal(entries_right);
    assert(of.2.take(n).push(of.2[n]) =~= of.2.take(n + 1));
    reveal(may_skip);
    assert forall|m: int| n + 1 <= m < of.2.len() implies ws.1@.len() <= (
    #[trigger] of.2[m]).lo by {
        lemma_slices_order(of.2, n, m);
    }
}

/// The next event starts no slice, and its entry was appended to `ws.0`, which gave `ws.1`. `e` is
/// what the entry took from the session.
proof fn lemma_upto_push<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    hu: HostUnits<K::Unit>,
    of: (InvocationParts, (InvocationFrame, SideIndices), Seq<RunAt>),
    ws: (WorkList, WorkList),
    n: int,
    e: SessionInput,
)
    requires
        made_upto::<B, K>(k, hu, of, ws.0, n),
        may_skip(of.0, of.1.1, of.2) && (n < of.2.len() ==> of.2[n].lo != ws.0@.len()),
        ws.0@.len() < of.0.events.events@.len() && ws.1@.len() == ws.0@.len() + 1
            && ws.1@.drop_last() == ws.0@,
        holds_unsliced_events(ws.1, of.2.take(n)),
        work_right(
            *of.0.deployment,
            of.0.plan as int,
            of.0.events.events@,
            ws.0@.len() as int,
            (of.1.0, of.1.1, e),
            ws.1@.last(),
        ),
        extra_right::<B, K>(k, hu, of.0, ws.0@.len() as int, of.1.0, e),
        slot_right(of.0, ws.0@.len() as int, ws.0@, e),
    ensures
        made_upto::<B, K>(k, hu, of, ws.1, n),
{
    reveal(made_upto);
    assert forall|m: int| n <= m < of.2.len() implies ws.1@.len() <= (#[trigger] of.2[m]).lo by {
        assert(of.2[n].lo >= ws.0@.len());
        if n < m {
            reveal(may_skip);
            lemma_slices_order(of.2, n, m);
        }
    }
    lemma_one_item::<B, K>(k, hu, of.0, of.1, ws.0@, ws.1@, e);
}

/// Once the list has every event, it is right, and all slices were left out.
proof fn lemma_upto_end<B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    hu: HostUnits<K::Unit>,
    of: (InvocationParts, (InvocationFrame, SideIndices), Seq<RunAt>),
    ws: WorkList,
    n: int,
)
    requires
        made_upto::<B, K>(k, hu, of, ws, n),
        may_skip(of.0, of.1.1, of.2) && ws@.len() == of.0.events.events@.len(),
    ensures
        works_right::<B, K>(k, hu, of.0, of.1, ws@) && holds_unsliced_events(ws, of.2),
{
    reveal(made_upto);
    assert(n == of.2.len()) by {
        reveal(may_skip);
        if n < of.2.len() {
            assert(of.2[n].lo < of.2[n].hi <= ws@.len());
        }
    }
    assert(of.2.take(n) =~= of.2);
    reveal(works_right);
}

/// **The work list of a record** at `at.0`, its final frame, with the side indices `at.1`. `k` is
/// the host kernel with the session's one list of its units, in which a host event names its unit;
/// `hu` are the plan's host units on the host that fills the slots. The events of each slice in
/// `skip` are submitted as one replay, so the list stores no entries for them, but it still denotes
/// the whole plan's list. A refusal has the event's number.
pub fn record_works<'a, B: Backend, K: HostKernel<B>>(
    k: (&K, &[K::Unit]),
    hu: &HostUnits<K::Unit>,
    x: &InvocationParts<'_, 'a>,
    at: (&InvocationFrame, &SideIndices),
    skip: &[RunAt],
) -> (r: Result<WorkList<'a>, (usize, WorkListError)>)
    requires
        x.plan < x.deployment.plans@.len(),
        x.read_sources.of@.len() == x.events.events@.len(),
        launches_kept(*x.deployment, x.plan as int, x.events.events@, x.launches@),
        hu.listed_in(k.1@),
        may_skip(*x, *at.1, skip@),
        bases_indexed(at.0.bases@),
    ensures
        r matches Ok(ws) ==> works_right::<B, K>((*k.0, k.1@), *hu, *x, (*at.0, *at.1), ws@)
            && holds_unsliced_events(ws, skip@),
{
    let n = x.events.events.len();
    // Besides its launches a record has few events: the fills, the uploads and the read-backs of
    // its GPUs.
    let mut ws = WorkList::new(
        if skip.is_empty() {
            n
        } else {
            16
        },
    );
    let mut s: usize = 0;
    let ghost kk = (*k.0, k.1@);
    let ghost of = (*x, (*at.0, *at.1), skip@);
    proof {
        lemma_upto_start::<B, K>(kk, *hu, of, ws);
        lemma_upto_reads::<B, K>(kk, *hu, of, ws, 0);
    }
    while ws.len() < n
        invariant
            x.plan < x.deployment.plans@.len() && n == x.events.events@.len()
                && x.read_sources.of@.len() == n,
            launches_kept(*x.deployment, x.plan as int, x.events.events@, x.launches@),
            hu.listed_in(k.1@) && kk == (*k.0, k.1@) && of == (*x, (*at.0, *at.1), skip@),
            may_skip(*x, *at.1, skip@),
            bases_indexed(at.0.bases@),
            made_upto::<B, K>(kk, *hu, of, ws, s as int),
            s <= skip@.len() && ws@.len() <= n && ws.spec_stored_len() == ws@.len(),
        decreases n - ws.spec_stored_len(),
    {
        let done = Ghost(skip@.take(s as int));
        let i = ws.len();
        let ghost before = ws;
        proof {
            lemma_upto_reads::<B, K>(kk, *hu, of, ws, s as int);
        }
        if s < skip.len() && skip[s].lo == i {
            let es: Ghost<Seq<EventWork<'a>>> = Ghost(
                lemma_upto_slice::<B, K>(kk, *hu, of, ws, s as int),
            );
            ws.skip(&skip[s], es, done);
            proof {
                lemma_upto_skip::<B, K>(kk, *hu, of, (before, ws), s as int);
                lemma_upto_reads::<B, K>(kk, *hu, of, ws, s + 1);
            }
            s += 1;
            continue;
        }
        match next_item::<B, K>(k, hu, x, (&ws, done), at) {
            Ok((w, e)) => {
                ws.push(w, done);
                proof {
                    assert(ws@.drop_last() =~= before@);
                    lemma_upto_push::<B, K>(kk, *hu, of, (before, ws), s as int, e@);
                    lemma_upto_reads::<B, K>(kk, *hu, of, ws, s as int);
                }
            },
            Err(why) => return Err((i, why)),
        }
    }
    proof {
        lemma_upto_end::<B, K>(kk, *hu, of, ws, s as int);
    }
    Ok(ws)
}

} // verus!
/// The refusals, in a module of their own so that the lint exception below covers only the
/// accessors that Verus generates for them.
mod refused {
    #![cfg_attr(
        verus_keep_ghost,
        allow(
            missing_docs,
            reason = "Verus adds undocumented accessors for the data of each variant"
        )
    )]
    use coral_runtime_runner::runner::event_work::WorkRefused;
    use vstd::prelude::*;

    verus! {

/// Why a record's work list was not made.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WorkListError {
    /// `build_record_event` refused the event.
    EventRefused(WorkRefused),
    /// The host lists no kernel unit for the event's unit.
    NoKernelUnit,
    /// The unit does not bind at the record's arguments.
    NotBound,
    /// No bytes were given at the unit's source range.
    NoBytes,
    /// The item that fills the slot of an upload is not a host unit before it.
    NoSlot,
}

} // verus!
}
