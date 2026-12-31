//! **Every device home made at startup is memory that the backend gave** (`made_given`).
//!
//! Startup makes the list of homes while [`StartupArena`] owns the handles.
//! [`allocate_device_range`] adds a device's home to that list: the arena gives a buffer, and the
//! home is the range of that buffer. `ranges_given_by_handles` states it for the whole list: each
//! home that is not on a host lies in one range that some handle gave, and starts at a multiple
//! of 256. Adding a home on a host keeps `ranges_given_by_handles` (`lemma_host_home`), and so does
//! taking a slot (`lemma_homes_in_kept`). `freeze` returns the same handles, so
//! `ranges_given_by_handles` holds for the handles in the session's `Sides`.
//!
//! `lemma_made_given` then concludes `made_given` for a run whose given memory is that of the
//! handles (`given_of`). It is used once, at startup: a run's given memory and the homes made at
//! startup never change.
use super::homes::{AllocationRangeKind, AllocationRange};
#[cfg(verus_keep_ghost)]
use super::{
    args_given::{range_given_by_backend, made_given},
    homes::opened::host_row,
    producer::{given_of, lemma_given_has},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::sides::Sides;
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::arena::{closed_with, same_devs};
use coral_runtime_plugin::plugin::arena::{StartupArena, ArenaRefusedAndClosed};
use coral_runtime_plugin::plugin::backend::Backend;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{same_handle, HandleView};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Run;
use vstd::prelude::*;

verus! {

/// Home `h` lies in range `x`, on the same device.
spec fn in_range(h: AllocationRange, x: (DeviceId, int, nat)) -> bool {
    let end = x.1 + x.2;
    x.0 == DeviceId(h.device as nat) && x.1 <= h.first && h.first + h.size <= end
}

/// Home `h` starts at a multiple of 256 and lies in one range that a handle of `devs` gave.
#[verifier::opaque]
spec fn range_given_by_handle<B: Backend>(devs: Seq<B>, h: AllocationRange) -> bool {
    let starts = h.first % 256 == 0;
    &&& starts
    &&& exists|e: int, g: int|
        0 <= e < devs.len() && 0 <= g < devs[e].view().given.len() && in_range(
            h,
            #[trigger] devs[e].view().given[g],
        )
}

/// **Every device home of `list` is memory that a handle gave**: each home that is not on a host
/// lies in one range that a handle of `devs` gave, and starts at a multiple of 256.
#[verifier::opaque]
pub closed spec fn ranges_given_by_handles<B: Backend>(
    d: DeploymentData,
    devs: Seq<B>,
    list: Seq<AllocationRange>,
) -> bool {
    forall|i: int|
        0 <= i < list.len() && !host_row(d, list[i].device) ==> #[trigger] range_given_by_handle(
            devs,
            list[i],
        )
}

/// The empty list satisfies `ranges_given_by_handles`.
pub proof fn lemma_no_homes<B: Backend>(d: DeploymentData, devs: Seq<B>)
    ensures
        ranges_given_by_handles(d, devs, Seq::empty()),
{
    reveal(ranges_given_by_handles);
}

/// A list with one more home on a host still satisfies `ranges_given_by_handles`.
pub proof fn lemma_host_home<B: Backend>(
    d: DeploymentData,
    devs: Seq<B>,
    list: Seq<AllocationRange>,
    h: AllocationRange,
)
    requires
        ranges_given_by_handles(d, devs, list),
        host_row(d, h.device),
    ensures
        ranges_given_by_handles(d, devs, list.push(h)),
{
    reveal(ranges_given_by_handles);
    let next = list.push(h);
    assert forall|i: int|
        0 <= i < next.len() && !host_row(
            d,
            next[i].device,
        ) implies #[trigger] range_given_by_handle(devs, next[i]) by {
        assert(next[i] == list[i]);
    }
}

/// If the handles `b` gave the same device memory as `a`, `ranges_given_by_handles` holds for them
/// too. `StartupArena::slot` ensures this of its handles.
pub proof fn lemma_homes_in_kept<B: Backend>(
    d: DeploymentData,
    a: Seq<B>,
    b: Seq<B>,
    list: Seq<AllocationRange>,
)
    requires
        ranges_given_by_handles(d, a, list),
        same_devs(a, b),
    ensures
        ranges_given_by_handles(d, b, list),
{
    reveal(same_devs);
    reveal(same_handle);
    lemma_homes_in_grown(d, a, b, list);
}

/// It also holds if each handle of `b` gave at least what that of `a` gave, whatever else changed.
/// A call of `Sides` keeps what each handle gave.
pub proof fn lemma_homes_in_grown<B: Backend>(
    d: DeploymentData,
    a: Seq<B>,
    b: Seq<B>,
    list: Seq<AllocationRange>,
)
    requires
        ranges_given_by_handles(d, a, list),
        a.len() == b.len(),
        forall|e: int|
            0 <= e < a.len() ==> (#[trigger] a[e]).view().given.is_prefix_of(b[e].view().given),
    ensures
        ranges_given_by_handles(d, b, list),
{
    reveal(ranges_given_by_handles);
    assert forall|i: int|
        0 <= i < list.len() && !host_row(
            d,
            list[i].device,
        ) implies #[trigger] range_given_by_handle(b, list[i]) by {
        assert(range_given_by_handle(a, list[i]));
        reveal(range_given_by_handle);
        let (e, g) = choose|e: int, g: int|
            0 <= e < a.len() && 0 <= g < a[e].view().given.len() && in_range(
                list[i],
                #[trigger] a[e].view().given[g],
            );
        assert(a[e].view().given.is_prefix_of(b[e].view().given));
        assert(b[e].view().given[g] == a[e].view().given[g]);
    }
}

/// **Makes one device home**: `size` bytes that handle `e` gives through the arena, added to the
/// end of `list`. The home is the whole range, and its first byte is at a multiple of 256. A
/// refusal consumes the arena and closes the devices, so verified startup ends. `alike` is a hint
/// for the handle (`AllocPermit::alike`).
pub fn allocate_device_range<B: Backend>(
    d: Ghost<DeploymentData>,
    arena: StartupArena<B>,
    e: usize,
    (size, alike): (u64, u64),
    list: &mut Vec<AllocationRange>,
) -> (r: Result<StartupArena<B>, ArenaRefusedAndClosed>)
    requires
        e < arena.devs().len(),
        ranges_given_by_handles(d@, arena.devs(), old(list)@),
    ensures
        r matches Err(x) ==> final(list)@ == old(list)@ && closed_with(arena.devs(), x),
        r matches Ok(a) ==> {
            let (v, h) = (arena.devs()[e as int].view(), final(list)@.last());
            &&& ranges_given_by_handles(d@, a.devs(), final(list)@)
            &&& final(list)@ == old(list)@.push(h) && h.device == v.device.0 && h.size == size
                && h.kind is Memory
            &&& a.given() == arena.given() && a.limit() == arena.limit() && a.sid() == arena.sid()
                && a.deployment() == arena.deployment()
            &&& a.hosts() == arena.hosts() && a.comms() == arena.comms()
            &&& a.devs().len() == arena.devs().len()
            &&& forall|o: int|
                0 <= o < arena.devs().len() && o != e ==> #[trigger] a.devs()[o] == arena.devs()[o]
            &&& a.devs()[e as int].view() == (HandleView {
                given: v.given.push((v.device, h.first as int, h.size as nat)),
                ..v
            })
        },
{
    let ghost (devs, homes) = (arena.devs(), list@);
    let (a, x) = arena.buffer(e, size, alike)?;
    list.push(
        AllocationRange {
            device: x.device_id(),
            first: x.base_addr(),
            size,
            kind: AllocationRangeKind::Memory,
        },
    );
    proof {
        let (next, h) = (a.devs(), list@.last());
        assert forall|o: int| 0 <= o < devs.len() implies (
        #[trigger] devs[o]).view().given.is_prefix_of(next[o].view().given) by {
            if o != e {
                assert(next[o] == devs[o]);
            }
        }
        lemma_homes_in_grown(d@, devs, next, homes);
        assert(range_given_by_handle(next, h)) by {
            reveal(range_given_by_handle);
            let g = devs[e as int].view().given.len() as int;
            assert(in_range(h, next[e as int].view().given[g]));
        }
        reveal(ranges_given_by_handles);
        assert forall|i: int|
            0 <= i < list@.len() && !host_row(
                d@,
                list@[i].device,
            ) implies #[trigger] range_given_by_handle(next, list@[i]) by {
            if i < homes.len() {
                assert(list@[i] == homes[i]);
            }
        }
    }
    Ok(a)
}

/// **`made_given`** for a run whose given memory is what the session's handles gave.
pub proof fn lemma_made_given<B: Backend>(
    d: DeploymentData,
    sides: &Sides<B>,
    r: Run,
    made: Seq<AllocationRange>,
)
    requires
        ranges_given_by_handles(d, sides.devices(), made),
        r.given == given_of(sides),
    ensures
        made_given(d, r, made),
{
    reveal(made_given);
    reveal(ranges_given_by_handles);
    let devs = sides.devices();
    assert forall|i: int|
        0 <= i < made.len() && !host_row(
            d,
            made[i].device,
        ) implies #[trigger] range_given_by_backend(r, made[i]) by {
        assert(range_given_by_handle(devs, made[i]));
        reveal(range_given_by_handle);
        reveal(range_given_by_backend);
        let (e, g) = choose|e: int, g: int|
            0 <= e < devs.len() && 0 <= g < devs[e].view().given.len() && in_range(
                made[i],
                #[trigger] devs[e].view().given[g],
            );
        lemma_given_has(sides, e, g);
        let n = choose|n: int| 0 <= n < r.given.len() && r.given[n] == devs[e].view().given[g];
        assert(r.given[n].0 == DeviceId(made[i].device as nat));
    }
}

/// An ordinary case: two GPUs with one home each, the first smaller than its range, and one inbox
/// on the host, which no handle gave.
proof fn lemma_two_gpus(d: DeploymentData, r: Run, made: Seq<AllocationRange>)
    requires
        !host_row(d, 0) && !host_row(d, 1) && host_row(d, 2),
        r.given == seq![(DeviceId(0), 4096int, 1024nat), (DeviceId(1), 4096int, 512nat)],
        made == seq![
            AllocationRange {
                device: 0,
                first: 4096,
                size: 1000,
                kind: AllocationRangeKind::Memory,
            },
            AllocationRange {
                device: 1,
                first: 4096,
                size: 512,
                kind: AllocationRangeKind::Memory,
            },
            AllocationRange { device: 2, first: 9001, size: 64, kind: AllocationRangeKind::Inbox },
        ],
    ensures
        made_given(d, r, made),
{
    reveal(made_given);
    reveal(range_given_by_backend);
    assert forall|i: int|
        0 <= i < made.len() && !host_row(
            d,
            made[i].device,
        ) implies #[trigger] range_given_by_backend(r, made[i]) by {
        assert(i == 0 || i == 1);
        assert(r.given[i].0 == DeviceId(made[i].device as nat));
    }
}

/// Control: a home one byte longer than the only given range is refused.
proof fn lemma_longer_home(d: DeploymentData, r: Run, made: Seq<AllocationRange>, i: int)
    requires
        0 <= i < made.len(),
        !host_row(d, made[i].device),
        made[i].size > 0,
        r.given == seq![
            (DeviceId(made[i].device as nat), made[i].first as int, (made[i].size - 1) as nat),
        ],
    ensures
        !made_given(d, r, made),
{
    reveal(made_given);
    reveal(range_given_by_backend);
    assert(!range_given_by_backend(r, made[i]));
}

/// Control: a home whose first address is not a multiple of 256 is refused, whatever was given.
proof fn lemma_unaligned_home(d: DeploymentData, r: Run, made: Seq<AllocationRange>, i: int)
    requires
        0 <= i < made.len(),
        !host_row(d, made[i].device),
        made[i].first % 256 != 0,
    ensures
        !made_given(d, r, made),
{
    reveal(made_given);
    reveal(range_given_by_backend);
    assert(!range_given_by_backend(r, made[i]));
}

} // verus!
