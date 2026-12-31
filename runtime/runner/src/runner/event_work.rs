//! **One event of a record, from the plan's event list** (`build_record_event`): what `events_of`
//! worked out once at open, at one record's arguments. A launch carries the event's whole launch
//! list on every device it runs on (the pack takes this device's own; a collective's needs the
//! whole list). A copy's source and destination are those of the launch's own call at the record's
//! frame (`copy_ranges`). An upload names the fill that the plan pairs it with. A host unit names
//! the device whose slot it fills. What the plan does not say comes from the caller, one value for
//! each event (`SessionInput`): for a host unit, its index among the record's host units, its
//! source bytes and the two ranges that its kernel binds. Nothing is classified or searched for:
//! the device or host of an event takes one look-up.
use crate::runner::copy_ranges::copy_ranges;
#[cfg(verus_keep_ghost)]
use crate::runner::copy_ranges::copies;
#[cfg(verus_keep_ghost)]
use crate::runner::plan_events::{event_data, lemma_event_parts, owner_device_id};
use crate::runner::plan_events::{Doing as PlanDoing, PlanEvents, PlanOwner, UploadFrom};
use crate::runner::record::{Doing, EventWork, LogOwner};
#[cfg(verus_keep_ghost)]
use crate::runner::run_order::plan_before;
use coral_plan_ir::data::DeploymentData;
use coral_runtime_plugin::plugin::backend::{PackIn, InvocationFrame};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::DevRange;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
use vstd::prelude::*;

pub use variants::{SessionInput, WorkRefused};

verus! {

/// For each device index of the deployment, the index among the sides, made once at open:
/// `devices[x]` is that of device `x` among the sides' devices, `hosts[x]` that of host `x` among
/// their hosts.
pub struct SideIndices {
    /// Device `x` of the table is the sides' device `devices[x]`.
    pub devices: Vec<Option<usize>>,
    /// Host `x` of the table is the sides' host `hosts[x]`.
    pub hosts: Vec<Option<usize>>,
}

/// The launches of event `e` at frame `frame` are one copy on device `x`, from `src` to `dst`,
/// which have one length of at least one byte (`copies`, over any pack input with these launches
/// and this frame).
#[verifier::opaque]
pub open spec fn copy_at(
    e: coral_plan_ir::data::EventData,
    frame: InvocationFrame,
    x: u64,
    src: DevRange,
    dst: DevRange,
) -> bool {
    &&& src.len() == dst.len() && src.len() > 0
    &&& exists|pk: PackIn|
        pk.launches@ == e.launches@ && *pk.frame == frame && #[trigger] copies(
            pk,
            DeviceId(x as nat),
            src,
            dst,
        )
}

/// The map takes the plan's device or host `p` to `r` of the sides.
#[verifier::opaque]
pub open spec fn maps_owner(m: SideIndices, p: PlanOwner, r: LogOwner) -> bool {
    match (p, r) {
        (PlanOwner::Device(x), LogOwner::Device(s)) => x < m.devices@.len() && m.devices@[x as int]
            == Some(s),
        (PlanOwner::Host(x), LogOwner::Host(s)) => x < m.hosts@.len() && m.hosts@[x as int] == Some(
            s,
        ),
        _ => false,
    }
}

/// **`w` is event `i` of the plan's list at the record's frame.** Its occurrence is the plan's
/// event, and its device or host is the plan's under the map. It names the plan's events that come
/// before it (`plan_before`). By kind:
///
/// - a launch entry carries the event's whole launch list, with a launch on its device;
/// - a copy is the launch's own call at the frame (`copies`);
/// - an upload has the plan's fill and reads the slot that the caller names;
/// - a copy whose kept slot the caller names is one into that slot (`Keep`) or, for an upload
///   without a fill, one out of it (`RestoreCopy`);
/// - a host unit fills the slot of the device of the upload that the plan pairs it with, with the
///   caller's unit, bytes and ranges.
#[verifier::opaque]
pub open spec fn work_right(
    d: DeploymentData,
    q: int,
    pe: Seq<crate::runner::plan_events::PlanEvent>,
    i: int,
    x: (InvocationFrame, SideIndices, SessionInput),
    w: EventWork,
) -> bool {
    let (frame, m, extra) = x;
    let p = pe[i];
    let e = event_data(d, q, p.unit as int, p.local as int);
    &&& w.unit as int == p.unit as int && w.local as int == p.local as int
    &&& maps_owner(m, p.owner, w.owner)
    &&& w.after@ == plan_before(d.den(), q as nat, p.unit as int, p.local as int)
    &&& match p.doing {
        PlanDoing::Launch { lo, hi } => w.work matches Doing::Launch(ls) && ls@ == e.launches@ && lo
            < hi <= e.launches@.len(),
        PlanDoing::Upload { from: UploadFrom::Unit { event }, .. } => w.work matches Doing::Upload {
            dst,
            fill,
        } && fill == event && (extra matches SessionInput::Slot { from: src } && copy_at(
            e,
            frame,
            owner_device_id(p.owner),
            src,
            dst,
        )),
        PlanDoing::Upload { from: UploadFrom::Nothing, .. } => w.work matches Doing::RestoreCopy {
            src,
            dst,
        } && extra == (SessionInput::Kept { at: src }) && copy_at(
            e,
            frame,
            owner_device_id(p.owner),
            src,
            dst,
        ),
        PlanDoing::Read { .. } => if extra is Kept {
            w.work matches Doing::Keep { src, dst } && extra == (SessionInput::Kept { at: dst })
                && copy_at(e, frame, owner_device_id(p.owner), src, dst)
        } else {
            w.work matches Doing::Read { src, dst } && copy_at(
                e,
                frame,
                owner_device_id(p.owner),
                src,
                dst,
            )
        },
        PlanDoing::Host { feeds, .. } => w.work matches Doing::Host { dev, unit, from, dst }
            && feeds < pe.len() && maps_owner(m, pe[feeds as int].owner, LogOwner::Device(dev))
            && extra == (SessionInput::Host { unit, from, dst }),
    }
}

/// **Event `i` of the plan's list at the record's frame.** Refused by name: a unit or event number
/// out of range, a device or host that the map does not name, a copy with no ranges at the frame
/// (no byte to move, or a term without a value), an `SessionInput` of the wrong kind, an upload
/// that the plan does not pair and for which the caller named no kept slot, or a copy at another
/// range than its slot's.
pub fn build_record_event<'a>(
    d: &'a DeploymentData,
    q: usize,
    pe: &PlanEvents,
    i: usize,
    x: (&InvocationFrame, &SideIndices, SessionInput<'a>),
) -> (r: Result<EventWork<'a>, WorkRefused>)
    requires
        q < d.plans@.len(),
        i < pe.events@.len(),
    ensures
        r matches Ok(w) ==> work_right(*d, q as int, pe.events@, i as int, (*x.0, *x.1, x.2), w),
{
    proof {
        reveal(work_right);
        reveal(copy_at);
        reveal(maps_owner);
    }
    let (frame, m, extra) = x;
    let p = pe.events[i];
    if p.unit > u32::MAX as usize || p.local > u32::MAX as usize {
        return Err(WorkRefused::OutOfRange);
    }
    let owner = match side_log_owner(m, p.owner) {
        Some(owner) => owner,
        None => return Err(WorkRefused::IdNotMapped),
    };
    let plan = &d.plans[q];
    if p.unit >= plan.units.len() {
        return Err(WorkRefused::OutOfRange);
    }
    let c = plan.units[p.unit].contract.0;
    if c >= d.contracts.len() as u64 {
        return Err(WorkRefused::OutOfRange);
    }
    let events = &d.contracts[c as usize].events;
    if p.local >= events.len() {
        return Err(WorkRefused::OutOfRange);
    }
    let e = &events[p.local];
    proof {
        lemma_event_parts(*d, q as int, p.unit as int, p.local as int, p.owner);
        assert(*e == event_data(*d, q as int, p.unit as int, p.local as int));
    }
    let pack = PackIn { launches: e.launches.as_slice(), frame };
    let dev = match p.owner {
        PlanOwner::Device(x) => x,
        PlanOwner::Host(x) => x,
    };
    let work = match p.doing {
        PlanDoing::Launch { lo, hi } => {
            if lo >= hi || hi > e.launches.len() {
                return Err(WorkRefused::OutOfRange);
            }
            Doing::Launch(e.launches.as_slice())
        },
        PlanDoing::Upload { from: UploadFrom::Unit { event }, .. } => {
            let slot = match extra {
                SessionInput::Slot { from } => from,
                _ => return Err(WorkRefused::WrongExtra),
            };
            let (src, dst) = match copy_ranges(&pack, dev) {
                Some(x) => x,
                None => return Err(WorkRefused::NoRanges),
            };
            if !src.same(&slot) {
                return Err(WorkRefused::OtherSlot);
            }
            proof {
                assert(pack.launches@ == e.launches@);
                assert(copy_at(*e, *frame, dev, src, dst));
            }
            Doing::Upload { dst, fill: event }
        },
        PlanDoing::Upload { from: UploadFrom::Nothing, .. } => {
            // No host code fills it, so the caller must name the kept slot that it reads.
            let at = match extra {
                SessionInput::Kept { at } => at,
                _ => return Err(WorkRefused::Unpaired),
            };
            let (src, dst) = match copy_ranges(&pack, dev) {
                Some(x) => x,
                None => return Err(WorkRefused::NoRanges),
            };
            if !src.same(&at) {
                return Err(WorkRefused::OtherSlot);
            }
            proof {
                assert(pack.launches@ == e.launches@);
                assert(copy_at(*e, *frame, dev, src, dst));
            }
            Doing::RestoreCopy { src, dst }
        },
        PlanDoing::Read { .. } => {
            let (src, dst) = match copy_ranges(&pack, dev) {
                Some(x) => x,
                None => return Err(WorkRefused::NoRanges),
            };
            proof {
                assert(pack.launches@ == e.launches@);
                assert(copy_at(*e, *frame, dev, src, dst));
            }
            if let SessionInput::Kept { at } = extra {
                if !dst.same(&at) {
                    return Err(WorkRefused::OtherSlot);
                }
                Doing::Keep { src, dst }
            } else {
                Doing::Read { src, dst }
            }
        },
        PlanDoing::Host { feeds, .. } => {
            if feeds >= pe.events.len() {
                return Err(WorkRefused::Unpaired);
            }
            let fr = side_log_owner(m, pe.events[feeds].owner);
            let dev_ix = match fr {
                Some(LogOwner::Device(s)) => s,
                _ => return Err(WorkRefused::IdNotMapped),
            };
            proof {
                assert(maps_owner(*m, pe.events@[feeds as int].owner, LogOwner::Device(dev_ix)));
            }
            match extra {
                SessionInput::Host { unit, from, dst } => {
                    proof {
                        assert(extra == (SessionInput::Host { unit, from, dst }));
                    }
                    Doing::Host { dev: dev_ix, unit, from, dst }
                },
                _ => return Err(WorkRefused::WrongExtra),
            }
        },
    };
    Ok(
        EventWork {
            unit: p.unit as u32,
            local: p.local as u32,
            owner,
            work,
            after: Ghost(plan_before(d.den(), q as nat, p.unit as int, p.local as int)),
        },
    )
}

/// A host unit's bytes and ranges are the ones that its caller gave.
pub proof fn lemma_host_work(
    d: DeploymentData,
    q: int,
    pe: Seq<crate::runner::plan_events::PlanEvent>,
    i: int,
    x: (InvocationFrame, SideIndices, SessionInput),
    w: EventWork,
)
    requires
        work_right(d, q, pe, i, x, w),
        w.work is Host,
    ensures
        w.work matches Doing::Host { unit, from, dst, .. } && x.2 == (SessionInput::Host {
            unit,
            from,
            dst,
        }),
{
    reveal(work_right);
}

/// The device or host of the sides that the map gives for the plan's `p`.
#[allow(clippy::manual_map, reason = "Verus-shaped match: the ensures reads each arm")]
pub fn side_log_owner(m: &SideIndices, p: PlanOwner) -> (r: Option<LogOwner>)
    ensures
        r matches Some(owner) ==> maps_owner(*m, p, owner),
{
    proof {
        reveal(maps_owner);
    }
    match p {
        PlanOwner::Device(x) => {
            if x >= m.devices.len() as u64 {
                return None;
            }
            match m.devices[x as usize] {
                Some(s) => Some(LogOwner::Device(s)),
                None => None,
            }
        },
        PlanOwner::Host(x) => {
            if x >= m.hosts.len() as u64 {
                return None;
            }
            match m.hosts[x as usize] {
                Some(s) => Some(LogOwner::Host(s)),
                None => None,
            }
        },
    }
}

} // verus!
mod variants {
    #![cfg_attr(
        verus_keep_ghost,
        allow(
            missing_docs,
            reason = "Verus adds undocumented accessors for the data of each variant"
        )
    )]
    use coral_runtime_plugin::plugin::host_sources::LiveHostSlice;
    use coral_runtime_plugin::plugin::backend::DevRange;
    use vstd::prelude::*;

    verus! {

/// Why `build_record_event` gave no work for an event.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WorkRefused {
    /// A unit, event or launch number out of range.
    OutOfRange,
    /// The map names no device or host of the sides for the event's.
    IdNotMapped,
    /// The copy has no ranges at the record's frame.
    NoRanges,
    /// The caller's `SessionInput` is not of the event's kind.
    WrongExtra,
    /// An upload that the plan does not pair with a fill, and for which the caller named no kept
    /// slot.
    Unpaired,
    /// A copy that starts or ends at another range than the slot that its fill left or that the
    /// caller named.
    OtherSlot,
}

/// What one event needs that the plan does not say.
#[derive(Clone, Copy)]
pub enum SessionInput<'a> {
    /// Nothing: a launch, a readback.
    Nothing,
    /// An upload of a fill: the slot that the fill leaves.
    Slot {
        /// The slot's range.
        from: DevRange,
    },
    /// A copy into a kept slot or out of one: the slot.
    Kept {
        /// The slot's range.
        at: DevRange,
    },
    /// A host unit: its index among the record's host units, its source, and the staging
    /// slot's range its kernel binds.
    Host {
        /// The unit, by index.
        unit: usize,
        /// The source: its bytes and their host range.
        from: LiveHostSlice<'a>,
        /// The staging slot's range.
        dst: DevRange,
    },
}

} // verus!
}
