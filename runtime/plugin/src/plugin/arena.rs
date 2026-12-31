//! A session's memory, given out before its first submission: device buffers, staging slots and
//! outboxes. [`StartupArena`] owns the devices' handles and the hosts' sides while it is open, so
//! nobody can submit or ask a handle for memory meanwhile. Every host range that it gives is apart
//! from every other, whichever handle gave it and whichever host names it (the hosts name one
//! memory). `freeze` gives the handles and sides back with two values. The [`SealedArena`] says
//! what was given and, of the handles and sides it is asked about, that they are all of the
//! session's, that no memory was given and that nothing was submitted since. The session's one
//! [`HostAddresses`] begins above every address given.
//!
//! The arena is made from the registered session, which it uses up, and from every handle and side
//! of it, whose device ids it checks when it opens. So a session has one arena and one list of
//! names, and no handle is left out whose memory a name could meet.
//!
//! **A refusal closes the devices.** The arena owns the communicators' tokens too, so each call
//! that refuses waits for every device, ends every communicator and only then drops the handles,
//! whose memory goes with them ([`ArenaRefusedAndClosed`]). A caller that stops for a reason of its
//! own calls [`StartupArena::close`]. An arena that is dropped closes nothing, and no type prevents
//! that.
//!
//! Pinned memory comes back only when its runtime closes, so nothing is given back here, and the
//! pinned bytes are counted against a bound: `room_for` checks the whole device initialization
//! against it before the first byte is pinned.
//!
//! Only the arena can ask a handle for memory: `Backend::alloc` and `Backend::alloc_slot` take an
//! [`AllocPermit`], which only this module makes. After `freeze` the arena is gone, so nobody has a
//! permit for the handles it gave back.
//!
//! A slot for one copy is not pinned, so the bound does not count it. Its addresses are apart from
//! all others like any slot's.
//!
//! Not promised: the bound counts the bytes asked for, not what the vendor rounds them up to, nor
//! the ring that a backend pins for the slots for one copy, so whoever sets the bound leaves room
//! for both. That the handles are unused when an arena takes them is a `requires` of `new`, which
//! plain Rust can ignore.
use crate::plugin::backend::{Backend, DevRange, FaultAt};
#[cfg(verus_keep_ghost)]
use crate::plugin::backend::Device;
#[cfg(verus_keep_ghost)]
use crate::plugin::backend::{apart_given, kept, same_handle, HandleView};
use crate::plugin::close::{close_devices, Closed};
use crate::plugin::host::HostSide;
use crate::plugin::host_sources::HostAddresses;
#[cfg(verus_keep_ghost)]
use crate::plugin::open::{tokens_right, SealedCommunicatorsView};
use crate::plugin::joined::SealedCommunicators;
#[cfg(verus_keep_ghost)]
use crate::plugin::host_sources::ranges_below;
use coral_runtime_submission::registration::RegisteredSession;
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::execution::memory::DeviceId;
use coral_spec::execution::run::SessionId;
use vstd::prelude::*;

pub mod built_of;
mod given;
mod permit;
mod refuse;
pub use given::HostGiven;
pub use permit::AllocPermit;
#[cfg(verus_keep_ghost)]
pub use refuse::{all_ended, closed_with, ended, idle};
use refuse::refuse;
#[cfg(verus_keep_ghost)]
use refuse::{gave_since, lemma_tokens_kept};
pub use refuse::ArenaRefusedAndClosed;

mod refused {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use crate::plugin::backend::Fault;
    use vstd::prelude::*;

    verus! {

/// Why the arena gave no memory.
#[derive(Debug)]
pub enum ArenaRefused {
    /// The bytes asked for would pass the arena's bound; the vendor was not asked.
    PastLimit { asked: u64, left: u64 },
    /// The whole device initialization does not fit, found before any of it is pinned.
    TooLarge { needed: u128, limit: u64 },
    /// The memory that a handle gave meets memory given before, by this handle or another one,
    /// whatever their device ids.
    RangesMeet { base: u64, len: u64 },
    /// A session without a device.
    NoDevice,
    /// A device id the session registered has no handle and no side here: its memory could meet a
    /// name.
    HeldBack { device_id: u64 },
    /// The session registered no device id, so nothing says which handles and sides are its.
    NoneRegistered,
    /// Two of the handles and sides are of one device id.
    SameDevice { device_id: u64 },
    /// Every registered device is there, and a handle or a side of another device id too.
    UnregisteredHandle { given: usize, registered: usize },
    /// A slot of no byte.
    Empty,
    /// The memory ends past the last address, or so near it that no number above is left for
    /// the names of host bytes.
    NoAddressLeft { base: u64, len: u64 },
    /// The handle failed.
    Failed { fault: Fault },
}

} // verus!
}
pub use refused::ArenaRefused;

verus! {

/// Two host ranges share no offset, whatever their device ids: hosts are names over one memory.
// verus-lint: allow(no-new-open-spec): two comparisons; a caller with two ranges reads them
pub open spec fn offsets_apart(a: DevRange, b: DevRange) -> bool {
    a.len() == 0 || b.len() == 0 || a.base() + a.len() <= b.base() || b.base() + b.len() <= a.base()
}

/// Range `x` shares no offset with any range of `given`.
// verus-lint: allow(no-new-open-spec): one forall over offsets_apart; the slots' ensures is stated over it
#[verifier::opaque]
pub open spec fn apart_from(given: Seq<DevRange>, x: DevRange) -> bool {
    forall|i: int| 0 <= i < given.len() ==> offsets_apart(#[trigger] given[i], x)
}

/// No two ranges of `given` share an offset.
// verus-lint: allow(no-new-open-spec): one forall over offsets_apart; what the arena gives its reader
#[verifier::opaque]
pub open spec fn all_apart(given: Seq<DevRange>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < given.len() ==> offsets_apart(#[trigger] given[i], #[trigger] given[j])
}

/// The sum of `lens`.
// verus-lint: allow(no-new-open-spec): a sum; the opener compares it with its bound
pub open spec fn sum_of(lens: Seq<u64>) -> nat
    decreases lens.len(),
{
    if lens.len() == 0 {
        0
    } else {
        sum_of(lens.drop_last()) + lens.last() as nat
    }
}

/// A usable handle that nothing was submitted to and no graph captured on, and whose every host
/// range is one of `given`.
#[verifier::opaque]
pub open spec fn unused<B: Backend>(
    b: B,
    d: Deployment,
    sid: SessionId,
    given: Seq<DevRange>,
) -> bool {
    &&& b.wf() && b.view().usable
    &&& idle(b.view())
    &&& b.view().sid == sid && b.view().deployment == d
    &&& forall|i: int|
        0 <= i < b.view().host_given.len() ==> given.contains(#[trigger] b.view().host_given[i])
}

/// How many host ranges the handles gave, all together.
pub closed spec fn count_given<B: Backend>(devs: Seq<B>) -> nat
    decreases devs.len(),
{
    if devs.len() == 0 {
        0
    } else {
        count_given(devs.drop_last()) + devs.last().view().host_given.len()
    }
}

/// The handles gave as many host ranges as `given` lists.
spec fn count_kept<B: Backend>(devs: Seq<B>, given: Seq<DevRange>) -> bool {
    let ok = count_given(devs) == given.len();
    ok
}

/// The handle that a permit for a slot of handle `d` names.
spec fn asked_handle<B: Backend>(devs: Seq<B>, d: int) -> HandleView {
    let on = devs[d];
    on.view()
}

/// Another handle at place `d` changes the count by what it gave more or less.
proof fn lemma_count_update<B: Backend>(devs: Seq<B>, d: int, b: B)
    requires
        0 <= d < devs.len(),
    ensures
        count_given(devs.update(d, b)) + devs[d].view().host_given.len() == count_given(devs)
            + b.view().host_given.len(),
    decreases devs.len(),
{
    let next = devs.update(d, b);
    if d == devs.len() - 1 {
        assert(next.drop_last() =~= devs.drop_last());
    } else {
        lemma_count_update(devs.drop_last(), d, b);
        assert(next.drop_last() =~= devs.drop_last().update(d, b));
    }
}

/// Handles that gave nothing count nothing.
proof fn lemma_count_none<B: Backend>(devs: Seq<B>)
    requires
        forall|d: int| 0 <= d < devs.len() ==> (#[trigger] devs[d]).view().host_given.len() == 0,
    ensures
        count_given(devs) == 0,
    decreases devs.len(),
{
    if devs.len() > 0 {
        lemma_count_none(devs.drop_last());
    }
}

/// A handle as its backend's open gives it is unused.
pub proof fn lemma_fresh_unused<B: Backend>(b: B)
    requires
        b.wf() && b.view().usable,
        b.view().log.len() == 0,
        b.view().maybe_in_flight.len() == 0,
        b.view().graph_comms.dom().is_empty(),
        b.view().host_given.len() == 0,
    ensures
        unused(b, b.view().deployment, b.view().sid, Seq::empty()),
{
    reveal(unused);
}

/// One more range given keeps a handle unused that gave no other.
proof fn lemma_unused_more<B: Backend>(
    b0: B,
    b: B,
    d: Deployment,
    sid: SessionId,
    given: Seq<DevRange>,
    x: DevRange,
)
    requires
        unused(b0, d, sid, given),
        b.wf() && b.view().usable,
        same_handle(b0.view(), b.view()),
        b.view().log == b0.view().log && b.view().maybe_in_flight == b0.view().maybe_in_flight,
        b.view().host_given == b0.view().host_given || b.view().host_given
            == b0.view().host_given.push(x),
    ensures
        unused(b, d, sid, given.push(x)),
{
    reveal(unused);
    reveal(same_handle);
    let g = given.push(x);
    assert forall|i: int| 0 <= i < b.view().host_given.len() implies g.contains(
        #[trigger] b.view().host_given[i],
    ) by {
        if i < b0.view().host_given.len() {
            let y = b0.view().host_given[i];
            let k = choose|k: int| 0 <= k < given.len() && given[k] == y;
            assert(g[k] == y);
        } else {
            assert(g[given.len() as int] == x);
        }
    }
}

/// A host's side that ran nothing.
// verus-lint: allow(no-new-open-spec): HostSide::new's ensures, conjunct by conjunct
pub open spec fn side_unused(h: HostSide, sid: SessionId) -> bool {
    h.wf() && h.log().len() == 0 && h.sid() == sid
}

/// Device id `x` is that of one of the handles or sides.
// verus-lint: allow(no-new-open-spec): one membership over the handles and sides; whoever looks at every device reads it
#[verifier::opaque]
pub open spec fn device_id_held<B: Device>(devs: Seq<B>, hosts: Seq<HostSide>, x: u64) -> bool {
    (exists|d: int| 0 <= d < devs.len() && (#[trigger] devs[d]).view().device == DeviceId(x as nat))
        || (exists|h: int|
        0 <= h < hosts.len() && (#[trigger] hosts[h]).host() == DeviceId(x as nat))
}

/// Device id `x` is one of the device ids `registered`.
// verus-lint: allow(no-new-open-spec): one membership, with the bound that a device id has
pub open spec fn device_id_registered(registered: ISet<u64>, x: DeviceId) -> bool {
    x.0 <= u64::MAX && registered.contains(x.0 as u64)
}

/// **`devs` and `hosts` are the handles and sides of the device ids `registered`, each device id
/// once**: none is left out, none is there twice, and none has a device id that was not registered.
#[verifier::opaque]
pub open spec fn every_registered_device<B: Device>(
    registered: ISet<u64>,
    devs: Seq<B>,
    hosts: Seq<HostSide>,
) -> bool {
    &&& forall|x: u64| #[trigger] registered.contains(x) ==> device_id_held(devs, hosts, x)
    &&& forall|d: int|
        0 <= d < devs.len() ==> device_id_registered(registered, (#[trigger] devs[d]).view().device)
    &&& forall|h: int|
        0 <= h < hosts.len() ==> device_id_registered(registered, (#[trigger] hosts[h]).host())
    &&& forall|d1: int, d2: int|
        0 <= d1 < d2 < devs.len() ==> (#[trigger] devs[d1]).view().device != (
        #[trigger] devs[d2]).view().device
    &&& forall|h1: int, h2: int|
        0 <= h1 < h2 < hosts.len() ==> (#[trigger] hosts[h1]).host() != (
        #[trigger] hosts[h2]).host()
    &&& forall|d: int, h: int|
        0 <= d < devs.len() && 0 <= h < hosts.len() ==> (#[trigger] devs[d]).view().device != (
        #[trigger] hosts[h]).host()
}

/// `session` registered every device id of `d`, and `devs` and `hosts` hold every one it
/// registered: no handle of the session is held back.
pub closed spec fn all_held<B: Backend>(
    session: RegisteredSession,
    d: Deployment,
    devs: Seq<B>,
    hosts: Seq<HostSide>,
) -> bool {
    &&& forall|x: u64| x < d.devices.len() ==> #[trigger] session.taken().contains(x)
    &&& forall|x: u64| #[trigger] session.taken().contains(x) ==> device_id_held(devs, hosts, x)
}

/// `all_held` from its parts.
pub proof fn lemma_all_held<B: Backend>(
    session: RegisteredSession,
    d: Deployment,
    devs: Seq<B>,
    hosts: Seq<HostSide>,
)
    requires
        forall|x: u64| x < d.devices.len() ==> #[trigger] session.taken().contains(x),
        forall|x: u64| #[trigger]
            session.taken().contains(x) ==> (exists|i: int|
                0 <= i < devs.len() && (#[trigger] devs[i]).view().device == DeviceId(x as nat))
                || (exists|h: int|
                0 <= h < hosts.len() && (#[trigger] hosts[h]).host() == DeviceId(x as nat)),
    ensures
        all_held(session, d, devs, hosts),
{
    reveal(device_id_held);
}

/// The device ids of the handles, then the device ids of the sides.
fn held_ids<B: Backend>(devs: &[B], hosts: &[HostSide]) -> (r: Vec<u64>)
    requires
        forall|d: int| 0 <= d < devs@.len() ==> (#[trigger] devs@[d]).wf(),
        forall|h: int| 0 <= h < hosts@.len() ==> (#[trigger] hosts@[h]).wf(),
    ensures
        r@.len() == devs@.len() + hosts@.len(),
        forall|d: int|
            0 <= d < devs@.len() ==> DeviceId(#[trigger] r@[d] as nat) == devs@[d].view().device,
        forall|h: int|
            0 <= h < hosts@.len() ==> DeviceId(#[trigger] r@[devs@.len() + h] as nat)
                == hosts@[h].host(),
{
    let mut r: Vec<u64> = Vec::new();
    let mut d: usize = 0;
    while d < devs.len()
        invariant
            d <= devs@.len() && r@.len() == d,
            forall|i: int| 0 <= i < devs@.len() ==> (#[trigger] devs@[i]).wf(),
            forall|i: int|
                0 <= i < d ==> DeviceId(#[trigger] r@[i] as nat) == devs@[i].view().device,
        decreases devs@.len() - d,
    {
        r.push(devs[d].device_id());
        d += 1;
    }
    let mut h: usize = 0;
    while h < hosts.len()
        invariant
            h <= hosts@.len() && r@.len() == devs@.len() + h,
            forall|i: int| 0 <= i < hosts@.len() ==> (#[trigger] hosts@[i]).wf(),
            forall|i: int|
                0 <= i < devs@.len() ==> DeviceId(#[trigger] r@[i] as nat)
                    == devs@[i].view().device,
            forall|i: int|
                0 <= i < h ==> DeviceId(#[trigger] r@[devs@.len() + i] as nat) == hosts@[i].host(),
        decreases hosts@.len() - h,
    {
        r.push(hosts[h].host_id());
        h += 1;
    }
    r
}

/// Where `x` first is in `ids`.
fn place(ids: &[u64], x: u64) -> (r: Option<usize>)
    ensures
        r matches Some(k) ==> k < ids@.len() && ids@[k as int] == x && forall|i: int|
            0 <= i < k ==> ids@[i] != x,
        r is None ==> !ids@.contains(x),
{
    let mut k: usize = 0;
    while k < ids.len()
        invariant
            k <= ids@.len(),
            forall|i: int| 0 <= i < k ==> ids@[i] != x,
        decreases ids@.len() - k,
    {
        if ids[k] == x {
            return Some(k);
        }
        k += 1;
    }
    None
}

/// `ids`, the device ids of the handles and the sides, are exactly the device ids `registered` of a
/// session, each once.
spec fn ids_match(registered: Seq<u64>, ids: Seq<u64>) -> bool {
    &&& registered.len() > 0
    &&& forall|i: int, j: int| 0 <= i < j < ids.len() ==> ids[i] != ids[j]
    &&& forall|i: int| 0 <= i < registered.len() ==> ids.contains(#[trigger] registered[i])
    &&& ids.len() == registered.len()
}

/// Why `ids` are not a session's device ids; `None` only if they are. Each refusal has a planted
/// control that leaves it out: Verus refuses this function.
fn registered_ids_refusal(registered: &[u64], ids: &[u64]) -> (r: Option<ArenaRefused>)
    ensures
        r is None ==> ids_match(registered@, ids@),
{
    let none = registered.is_empty();
    if none {
        return Some(ArenaRefused::NoneRegistered);
    }
    let mut j: usize = 0;
    while j < ids.len()
        invariant
            j <= ids@.len(),
            forall|a: int, b: int| 0 <= a < b < j ==> ids@[a] != ids@[b],
        decreases ids@.len() - j,
    {
        let twice = match place(ids, ids[j]) {
            Some(k) => k != j,
            None => true,
        };
        if twice {
            return Some(ArenaRefused::SameDevice { device_id: ids[j] });
        }
        j += 1;
    }
    let mut i: usize = 0;
    while i < registered.len()
        invariant
            i <= registered@.len(),
            forall|x: int| 0 <= x < i ==> ids@.contains(#[trigger] registered@[x]),
        decreases registered@.len() - i,
    {
        let held_back = place(ids, registered[i]).is_none();
        if held_back {
            return Some(ArenaRefused::HeldBack { device_id: registered[i] });
        }
        i += 1;
    }
    let other_count = ids.len() != registered.len();
    if other_count {
        return Some(
            ArenaRefused::UnregisteredHandle { given: ids.len(), registered: registered.len() },
        );
    }
    None
}

/// `every_registered_device` from what `registered_ids_refusal` checked: `of.0` are the device ids
/// registered and `of.1` those of the handles and the sides.
proof fn lemma_every_registered_device<B: Device>(
    registered: ISet<u64>,
    of: (Seq<u64>, Seq<u64>),
    devs: Seq<B>,
    hosts: Seq<HostSide>,
)
    requires
        of.0.no_duplicates() && ids_match(of.0, of.1),
        forall|x: u64| #[trigger] registered.contains(x) <==> of.0.contains(x),
        of.1.len() == devs.len() + hosts.len(),
        forall|d: int|
            0 <= d < devs.len() ==> DeviceId(#[trigger] of.1[d] as nat) == devs[d].view().device,
        forall|h: int|
            0 <= h < hosts.len() ==> DeviceId(#[trigger] of.1[devs.len() + h] as nat)
                == hosts[h].host(),
    ensures
        every_registered_device(registered, devs, hosts),
{
    reveal(every_registered_device);
    reveal(device_id_held);
    let (listed, ids) = of;
    let n = devs.len() as int;
    assert(ids.no_duplicates());
    listed.unique_seq_to_set();
    ids.unique_seq_to_set();
    assert(listed.to_set().subset_of(ids.to_set())) by {
        assert forall|x: u64| listed.to_set().contains(x) implies ids.to_set().contains(x) by {
            let i = choose|i: int| 0 <= i < listed.len() && listed[i] == x;
            assert(ids.contains(listed[i]));
        }
    }
    // As many of one as of the other, so none of the handles and sides is of another device id.
    vstd::set_lib::lemma_subset_equality(listed.to_set(), ids.to_set());
    assert forall|i: int| 0 <= i < ids.len() implies registered.contains(#[trigger] ids[i]) by {
        assert(ids.to_set().contains(ids[i]));
        assert(listed.to_set().contains(ids[i]));
    }
    assert forall|x: u64| #[trigger] registered.contains(x) implies device_id_held(
        devs,
        hosts,
        x,
    ) by {
        let i = choose|i: int| 0 <= i < listed.len() && listed[i] == x;
        assert(ids.contains(listed[i]));
        let k = choose|k: int| 0 <= k < ids.len() && ids[k] == x;
        if k < n {
            assert(devs[k].view().device == DeviceId(x as nat));
        } else {
            assert(ids[n + (k - n)] == x);
            assert(hosts[k - n].host() == DeviceId(x as nat));
        }
    }
    assert forall|d: int| 0 <= d < devs.len() implies device_id_registered(
        registered,
        (#[trigger] devs[d]).view().device,
    ) by {
        assert(registered.contains(ids[d]));
    }
    assert forall|h: int| 0 <= h < hosts.len() implies device_id_registered(
        registered,
        (#[trigger] hosts[h]).host(),
    ) by {
        assert(registered.contains(ids[n + h]));
    }
    assert forall|d1: int, d2: int| 0 <= d1 < d2 < devs.len() implies (
    #[trigger] devs[d1]).view().device != (#[trigger] devs[d2]).view().device by {
        assert(ids[d1] != ids[d2]);
    }
    assert forall|h1: int, h2: int| 0 <= h1 < h2 < hosts.len() implies (#[trigger] hosts[h1]).host()
        != (#[trigger] hosts[h2]).host() by {
        assert(ids[n + h1] != ids[n + h2]);
    }
    assert forall|d: int, h: int| 0 <= d < devs.len() && 0 <= h < hosts.len() implies (
    #[trigger] devs[d]).view().device != (#[trigger] hosts[h]).host() by {
        assert(ids[d] != ids[n + h]);
    }
}

/// Handles that kept their devices still hold every registered device id.
pub proof fn lemma_every_registered_device_kept<B: Device>(
    registered: ISet<u64>,
    a: Seq<B>,
    b: Seq<B>,
    hosts: Seq<HostSide>,
)
    requires
        every_registered_device(registered, a, hosts),
        a.len() == b.len(),
        forall|d: int| 0 <= d < a.len() ==> (#[trigger] b[d]).view().device == a[d].view().device,
    ensures
        every_registered_device(registered, b, hosts),
{
    reveal(every_registered_device);
    reveal(device_id_held);
    assert forall|x: u64| #[trigger] registered.contains(x) implies device_id_held(b, hosts, x) by {
        assert(device_id_held(a, hosts, x));
        if exists|d: int|
            0 <= d < a.len() && (#[trigger] a[d]).view().device == DeviceId(x as nat) {
            let d = choose|d: int|
                0 <= d < a.len() && (#[trigger] a[d]).view().device == DeviceId(x as nat);
            assert(b[d].view().device == DeviceId(x as nat));
        }
    }
    assert forall|d: int| 0 <= d < b.len() implies device_id_registered(
        registered,
        (#[trigger] b[d]).view().device,
    ) by {
        assert(device_id_registered(registered, a[d].view().device));
    }
    assert forall|d1: int, d2: int| 0 <= d1 < d2 < b.len() implies (#[trigger] b[d1]).view().device
        != (#[trigger] b[d2]).view().device by {
        assert(a[d1].view().device != a[d2].view().device);
    }
    assert forall|d: int, h: int| 0 <= d < b.len() && 0 <= h < hosts.len() implies (
    #[trigger] b[d]).view().device != (#[trigger] hosts[h]).host() by {
        assert(a[d].view().device != hosts[h].host());
    }
}

/// So are handles that are the same but for the host memory they gave.
proof fn lemma_every_registered_device_same<B: Backend>(
    registered: ISet<u64>,
    a: Seq<B>,
    b: Seq<B>,
    hosts: Seq<HostSide>,
)
    requires
        every_registered_device(registered, a, hosts),
        same_devs(a, b),
    ensures
        every_registered_device(registered, b, hosts),
{
    reveal(same_devs);
    reveal(same_handle);
    lemma_every_registered_device_kept(registered, a, b, hosts);
}

/// Every device buffer the handles gave ends at or below `n`.
#[verifier::opaque]
pub open spec fn buffers_below<B: Backend>(devs: Seq<B>, n: int) -> bool {
    forall|d: int, i: int|
        0 <= d < devs.len() && 0 <= i < devs[d].view().given.len() ==> (
        #[trigger] devs[d].view().given[i]).1 + devs[d].view().given[i].2 <= n
}

/// **A session's memory while it opens.** It owns the registered session, every handle and every
/// host's side, all with empty logs.
///
/// A session has one arena, since the registered session is used up:
///
/// ```compile_fail,E0382
/// use coral_runtime_plugin::plugin::{arena::StartupArena, backend::Backend, joined::SealedCommunicators, registration::RegisteredSession};
/// use vstd::prelude::Ghost;
/// fn two<B: Backend>(session: RegisteredSession, a: Vec<B>, b: Vec<B>) {
///     let _first = StartupArena::new(session, (a, SealedCommunicators::none()), vec![], 0, Ghost::assume_new());
///     let _second = StartupArena::new(session, (b, SealedCommunicators::none()), vec![], 0, Ghost::assume_new());
/// }
/// ```
pub struct StartupArena<B: Backend> {
    session: RegisteredSession,
    devs: Vec<B>,
    /// Each handle's communicator token, for the close.
    comms: SealedCommunicators<B>,
    hosts: Vec<HostSide>,
    /// What was given, of all handles.
    given: HostGiven,
    /// The bytes of the slots that are pinned: all but those for one copy.
    pinned: u64,
    limit: u64,
    /// The highest address that a host range or a device buffer given so far ends at, on any
    /// device.
    end: u64,
    deployment: Ghost<Deployment>,
}

impl<B: Backend> StartupArena<B> {
    /// Every log is empty; every range is apart from every other; the bytes pinned are within the
    /// bound; all memory given ends at or below `end`.
    #[verifier::type_invariant]
    closed spec fn inv(&self) -> bool {
        &&& forall|d: int|
            0 <= d < self.devs@.len() ==> unused(
                #[trigger] self.devs@[d],
                self.deployment@,
                self.session.sid(),
                self.given.given(),
            )
        &&& forall|h: int|
            0 <= h < self.hosts@.len() ==> side_unused(
                #[trigger] self.hosts@[h],
                self.session.sid(),
            )
        &&& tokens_right::<B>(self.comms@, self.devs@)
        &&& self.given.wf() && all_apart(self.given.given())
        &&& count_given(self.devs@) == self.given.given().len()
        &&& self.pinned <= self.limit
        &&& ranges_below(self.given.given(), self.end as int) && buffers_below(
            self.devs@,
            self.end as int,
        )
        &&& every_registered_device(self.session.taken(), self.devs@, self.hosts@)
    }

    /// The handles.
    pub closed spec fn devs(&self) -> Seq<B> {
        self.devs@
    }

    /// Each handle's communicator token.
    pub closed spec fn comms(&self) -> SealedCommunicatorsView<B> {
        self.comms@
    }

    /// The hosts' sides.
    pub closed spec fn hosts(&self) -> Seq<HostSide> {
        self.hosts@
    }

    /// Every host range given so far.
    pub closed spec fn given(&self) -> Seq<DevRange> {
        self.given.given()
    }

    /// The bytes of the slots given so far that stay pinned. A slot for one copy does not count: it
    /// is given addresses, and has memory only from a fill until its bytes are on their way.
    pub closed spec fn pinned(&self) -> nat {
        self.pinned as nat
    }

    /// The most bytes of host memory the session may pin.
    pub closed spec fn limit(&self) -> nat {
        self.limit as nat
    }

    /// The session.
    pub closed spec fn sid(&self) -> SessionId {
        self.session.sid()
    }

    /// The device ids that the session registered.
    pub closed spec fn registered(&self) -> ISet<u64> {
        self.session.taken()
    }

    /// The deployment the handles were opened for.
    pub closed spec fn deployment(&self) -> Deployment {
        self.deployment@
    }

    /// The arena of the session that `session` belongs to, made from every handle and side that it
    /// registered, each as its open gave it. `opened` has the handles and the communicator token of
    /// each. `limit`: the bytes that the session may pin.
    ///
    /// Refused by name, so that every caller has to handle it: a session without a device, and
    /// handles and sides that are not the session's device ids, each once. A refusal closes the
    /// devices. Not checked at run time, since a session has no value there: that the handles and
    /// sides are of this session and not of another one with the same device ids. The `requires`
    /// says it, and the lint `no-plain-calls-requires` refuses a plain caller.
    pub fn new(
        session: RegisteredSession,
        opened: (Vec<B>, SealedCommunicators<B>),
        hosts: Vec<HostSide>,
        limit: u64,
        deployment: Ghost<Deployment>,
    ) -> (r: Result<Self, ArenaRefusedAndClosed>)
        requires
            all_held(session, deployment@, opened.0@, hosts@),
            tokens_right::<B>(opened.1@, opened.0@),
            forall|d: int|
                0 <= d < opened.0@.len() ==> unused(
                    #[trigger] opened.0@[d],
                    deployment@,
                    session.sid(),
                    Seq::empty(),
                ) && opened.0@[d].view().given.len() == 0,
            forall|h: int|
                0 <= h < hosts@.len() ==> side_unused(#[trigger] hosts@[h], session.sid()),
        ensures
            r matches Ok(a) ==> {
                &&& opened.0@.len() > 0
                &&& a.devs() == opened.0@ && a.comms() == opened.1@ && a.hosts() == hosts@
                &&& a.given() == Seq::<DevRange>::empty() && a.pinned() == 0
                &&& a.limit() == limit && a.sid() == session.sid() && a.deployment() == deployment@
            },
            r matches Err(x) ==> closed_with(opened.0@, x),
    {
        let (devs, comms) = opened;
        let ghost v = devs@;
        proof {
            reveal(unused);
        }
        if devs.is_empty() {
            return Err(refuse(devs, comms, ArenaRefused::NoDevice, Ghost(v)));
        }
        // Checked at run time too, since nothing checks the `requires` of a plain caller.

        let ids = held_ids(devs.as_slice(), hosts.as_slice());
        let registered = session.device_ids();
        let ghost listed = registered@;
        if let Some(why) = registered_ids_refusal(registered, ids.as_slice()) {
            return Err(refuse(devs, comms, why, Ghost(v)));
        }
        proof {
            lemma_every_registered_device(session.taken(), (listed, ids@), devs@, hosts@);
            assert(all_apart(Seq::<DevRange>::empty())) by {
                reveal(all_apart);
            }
            assert forall|d: int| 0 <= d < devs@.len() implies (
            #[trigger] devs@[d]).view().host_given.len() == 0 by {
                assert(unused(devs@[d], deployment@, session.sid(), Seq::empty()));
                reveal(unused);
                if devs@[d].view().host_given.len() > 0 {
                    assert(Seq::<DevRange>::empty().contains(devs@[d].view().host_given[0]));
                }
            }
            lemma_count_none(devs@);
            reveal(ranges_below);
            reveal(buffers_below);
        }
        Ok(
            StartupArena {
                session,
                devs,
                comms,
                hosts,
                given: HostGiven::none(B::slot_grain()),
                pinned: 0,
                limit,
                end: 0,
                deployment,
            },
        )
    }

    /// **Closes the devices**, for a caller that stops device initialization for a reason of its
    /// own. [`ArenaRefusedAndClosed`] says what becomes of the slots.
    pub fn close(self) -> (r: Result<Closed, FaultAt>)
        ensures
            r matches Ok(c) ==> all_ended(self.devs(), c),
    {
        proof {
            use_type_invariant(&self);
            reveal(unused);
        }
        let r = close_devices(self.devs, self.comms);
        proof {
            if r is Ok {
                refuse::lemma_all_ended(self.devs(), self.devs(), r->Ok_0);
            }
        }
        r
    }

    /// Gives the arena back if every length of `lens`, the slots to be pinned, still fits. Called
    /// once, before the first slot is asked for. A refusal has both numbers, and closes the
    /// devices.
    pub fn room_for(self, lens: &[u64]) -> (r: Result<Self, ArenaRefusedAndClosed>)
        ensures
            r is Ok <==> self.pinned() + sum_of(lens@) <= self.limit(),
            r matches Ok(a) ==> a == self,
            r matches Err(x) ==> closed_with(self.devs(), x) && x.0 == (ArenaRefused::TooLarge {
                needed: (self.pinned() + sum_of(lens@)) as u128,
                limit: self.limit() as u64,
            }),
    {
        proof {
            use_type_invariant(&self);
            reveal(unused);
        }
        let n = lens.len();
        let mut needed: u128 = self.pinned as u128;
        assert(lens@.take(0) =~= Seq::<u64>::empty());
        let mut i: usize = 0;
        while i < n
            invariant
                n == lens@.len(),
                i <= n,
                needed == self.pinned + sum_of(lens@.take(i as int)),
                needed <= (i + 1) * u64::MAX,
            decreases lens@.len() - i,
        {
            assert(lens@.take(i + 1).drop_last() =~= lens@.take(i as int));
            needed += lens[i] as u128;
            i += 1;
        }
        assert(lens@.take(i as int) =~= lens@);
        if needed <= self.limit as u128 {
            Ok(self)
        } else {
            let ghost v = self.devs@;
            Err(
                refuse(
                    self.devs,
                    self.comms,
                    ArenaRefused::TooLarge { needed, limit: self.limit },
                    Ghost(v),
                ),
            )
        }
    }

    /// One slot of device `d` on host `host_id`, for a caller to use again and again: the arena
    /// takes none back. A slot of no byte is refused before the handle is asked. A refusal uses the
    /// arena up and closes the devices, so device initialization ends.
    ///
    /// `one_copy`: a slot for one copy after each fill (`SlotView::one_copy`). It is not pinned, so
    /// the bound does not count it; its addresses are apart from all others like any slot's.
    pub fn slot(self, d: usize, host_id: u64, len: u64, one_copy: bool) -> (r: Result<
        (Self, B::Slot),
        ArenaRefusedAndClosed,
    >)
        requires
            d < self.devs().len(),
            self.devs()[d as int].view().hosts.contains(DeviceId(host_id as nat)),
        ensures
            r matches Ok((a, s)) ==> {
                let x = B::slot(&s);
                &&& a.given() == self.given().push(x.range) && apart_from(self.given(), x.range)
                &&& a.pinned() == self.pinned() + if one_copy {
                    0
                } else {
                    len as int
                }
                &&& a.limit() == self.limit() && a.sid() == self.sid() && a.deployment()
                    == self.deployment()
                &&& same_devs(self.devs(), a.devs()) && a.comms() == self.comms() && a.hosts()
                    == self.hosts()
                &&& a.devs()[d as int].view().usable
                &&& x.on == (
                    self.sid(),
                    self.devs()[d as int].view().device,
                    self.devs()[d as int].view().number,
                )
                &&& x.range.base() + x.range.len() <= u64::MAX
                &&& x.device == self.devs()[d as int].view().device && x.range.device() == DeviceId(
                    host_id as nat,
                )
                &&& x.range.len() == len && x.bytes.len() == len && x.holds is None && x.one_copy
                    == one_copy
            },
            r matches Err(x) ==> closed_with(self.devs(), x),
            len == 0 ==> r matches Err((ArenaRefused::Empty, _)),
            len > 0 && !one_copy && self.pinned() + len > self.limit() ==> r matches Err(
                (ArenaRefused::PastLimit { .. }, _),
            ),
    {
        proof {
            use_type_invariant(&self);
            reveal(unused);
        }
        let ghost s0 = self;
        let (mut devs, comms) = (self.devs, self.comms);
        let mut given = self.given;
        let left = self.limit - self.pinned;
        if len == 0 {
            return Err(refuse(devs, comms, ArenaRefused::Empty, Ghost(s0.devs@)));
        }
        let pins = if one_copy {
            0
        } else {
            len
        };
        if pins > left {
            return Err(
                refuse(devs, comms, ArenaRefused::PastLimit { asked: len, left }, Ghost(s0.devs@)),
            );
        }
        let mut b = devs.remove(d);
        assert(b == s0.devs@[d as int]);
        let permit = AllocPermit::slot(
            &given,
            Ghost(asked_handle(s0.devs@, d as int)),
            host_id,
            len,
        );
        let got = b.alloc_slot(permit, host_id, len, one_copy);
        // The handle goes back among the others before anything is refused, since a refusal closes
        // them all.
        devs.insert(d, b);
        proof {
            reveal(same_handle);
            assert(devs@ =~= s0.devs@.update(d as int, b));
            assert(gave_since(s0.devs@[d as int].view(), b.view()));
        }
        let s = match got {
            Ok(s) => s,
            Err(fault) => return Err(
                refuse(devs, comms, ArenaRefused::Failed { fault }, Ghost(s0.devs@)),
            ),
        };
        // A slot refused here is dropped after the close.
        let range = B::slot_range(&s);
        let end = match end_after(self.end, &range) {
            Ok(n) => n,
            Err(why) => return Err(refuse(devs, comms, why, Ghost(s0.devs@))),
        };
        if !given.add(&range) {
            let why = ArenaRefused::RangesMeet { base: range.base_addr(), len: range.length() };
            return Err(refuse(devs, comms, why, Ghost(s0.devs@)));
        }
        proof {
            lemma_tokens_kept(comms@, s0.devs@, devs@);
            lemma_slot_given(
                (s0.devs@, devs@),
                d as int,
                (s0.given.given(), range),
                (s0.deployment@, s0.session.sid()),
                (s0.end as int, end as int),
            );
            lemma_every_registered_device_same(s0.session.taken(), s0.devs@, devs@, s0.hosts@);
        }
        let a = StartupArena {
            session: self.session,
            devs,
            comms,
            hosts: self.hosts,
            given,
            pinned: self.pinned + pins,
            limit: self.limit,
            end,
            deployment: self.deployment,
        };
        Ok((a, s))
    }

    /// One buffer of device `d`: the handle gives it apart from its earlier ones, and a device's
    /// memory is its own. A refusal uses the arena up and closes the devices. `alike` is a hint for
    /// the handle ([`AllocPermit::alike`]).
    pub fn buffer(self, d: usize, len: u64, alike: u64) -> (r: Result<
        (Self, DevRange),
        ArenaRefusedAndClosed,
    >)
        requires
            d < self.devs().len(),
        ensures
            r matches Ok((a, x)) ==> {
                &&& a.given() == self.given() && a.pinned() == self.pinned() && a.limit()
                    == self.limit() && a.sid() == self.sid() && a.deployment() == self.deployment()
                &&& a.comms() == self.comms() && a.hosts() == self.hosts()
                    && a.devs()[d as int].view().usable
                &&& a.devs().len() == self.devs().len()
                &&& forall|e: int|
                    0 <= e < self.devs().len() && e != d ==> #[trigger] a.devs()[e]
                        == self.devs()[e]
                &&& x.len() == len && x.device() == self.devs()[d as int].view().device && x.base()
                    % 256 == 0
                &&& apart_given(self.devs()[d as int].view().given, x)
                &&& a.devs()[d as int].view() == (HandleView {
                    given: self.devs()[d as int].view().given.push(
                        (x.device(), x.base() as int, x.len()),
                    ),
                    ..self.devs()[d as int].view()
                })
            },
            r matches Err(x) ==> closed_with(self.devs(), x),
    {
        proof {
            use_type_invariant(&self);
            reveal(unused);
        }
        let ghost s0 = self;
        let (mut devs, comms) = (self.devs, self.comms);
        let mut b = devs.remove(d);
        let permit = AllocPermit::buffer(&self.given, Ghost(b.view()), len, alike);
        let got = b.alloc(permit, len);
        devs.insert(d, b);
        proof {
            assert(devs@ =~= s0.devs@.update(d as int, b));
            reveal(kept);
            reveal(same_handle);
            assert(gave_since(s0.devs@[d as int].view(), b.view()));
        }
        let x = match got {
            Ok(x) => x,
            Err(fault) => return Err(
                refuse(devs, comms, ArenaRefused::Failed { fault }, Ghost(s0.devs@)),
            ),
        };
        let end = match end_after(self.end, &x) {
            Ok(n) => n,
            Err(why) => return Err(refuse(devs, comms, why, Ghost(s0.devs@))),
        };
        proof {
            lemma_tokens_kept(comms@, s0.devs@, devs@);
            lemma_count_update(s0.devs@, d as int, b);
            lemma_buffer_below(
                s0.given.given(),
                s0.devs@,
                devs@,
                (s0.end as int, end as int),
                (d as int, x),
            );
            lemma_every_registered_device_kept(s0.session.taken(), s0.devs@, devs@, s0.hosts@);
        }
        let a = StartupArena {
            session: self.session,
            devs,
            comms,
            hosts: self.hosts,
            given: self.given,
            pinned: self.pinned,
            limit: self.limit,
            end,
            deployment: self.deployment,
        };
        Ok((a, x))
    }

    /// **Ends the giving of memory.** The result has the handles with their tokens and the sides,
    /// all still unused, what was given, and the session's names of host bytes, which begin above
    /// all of it. This is the only maker of `HostAddresses`, and it uses up the arena, and with it
    /// the registered session, so no name was given before. If no number is above what was given,
    /// it refuses and the devices are closed.
    pub fn freeze(self, uses_copy_stream: bool) -> (r: Result<Frozen<B>, ArenaRefusedAndClosed>)
        ensures
            r matches Ok(x) ==> {
                &&& x.devs@ == self.devs() && x.comms@ == self.comms() && x.hosts@ == self.hosts()
                &&& tokens_right::<B>(x.comms@, x.devs@)
                &&& x.sealed.given() == self.given() && x.sealed.sid() == self.sid()
                    && x.sealed.deployment() == self.deployment()
                &&& x.sealed.sealed_for(x.devs@, x.hosts@)
                &&& x.sealed.registered() == self.registered() && x.sealed.uses_copy_stream()
                    == uses_copy_stream
                &&& x.sealed.wf()
                &&& x.sealed.pinned() == self.pinned() && x.sealed.limit() == self.limit()
                &&& x.names.sid() == self.sid() && x.names.names().len() == 0 && x.names.start()
                    == x.names.next() && !x.names.loaded()
                &&& ranges_below(self.given(), x.names.start() - 1) && buffers_below(
                    x.devs@,
                    x.names.start() - 1,
                )
            },
            r matches Err(x) ==> closed_with(self.devs(), x),
    {
        proof {
            use_type_invariant(&self);
            reveal(unused);
        }
        let ghost (sid, registered) = (self.session.sid(), self.session.taken());
        let ghost (g, v, n) = (self.given.given(), self.devs@, self.end as int);
        let Some(names) = HostAddresses::above(self.session, self.end) else {
            return Err(
                refuse(
                    self.devs,
                    self.comms,
                    ArenaRefused::NoAddressLeft { base: self.end, len: 0 },
                    Ghost(v),
                ),
            );
        };
        proof {
            reveal(ranges_below);
            reveal(buffers_below);
        }
        let sealed = SealedArena {
            given: Ghost(self.given.given()),
            members: Ghost(members(self.devs@, self.hosts@)),
            sid: Ghost(sid),
            registered: Ghost(registered),
            deployment: self.deployment,
            uses_copy_stream,
            pinned: Ghost(self.pinned as nat),
            limit: Ghost(self.limit as nat),
        };
        Ok(Frozen { devs: self.devs, comms: self.comms, hosts: self.hosts, sealed, names })
    }
}

/// What a session gets from its arena, once all memory is given.
pub struct Frozen<B: Backend> {
    /// The handles, unused.
    pub devs: Vec<B>,
    /// Each handle's communicator token, for the close.
    pub comms: SealedCommunicators<B>,
    /// The hosts' sides, unused.
    pub hosts: Vec<HostSide>,
    /// What was given.
    pub sealed: SealedArena,
    /// The session's names of host bytes, above all of it.
    pub names: HostAddresses,
}

/// The higher of `end` and the end of `x`. Refused: `x` ends past the last address.
fn end_after(end: u64, x: &DevRange) -> (r: Result<u64, ArenaRefused>)
    ensures
        r matches Ok(n) ==> end <= n && x.base() + x.len() <= n && (n == end || n == x.base()
            + x.len()),
{
    match x.base_addr().checked_add(x.length()) {
        Some(n) if n > end => Ok(n),
        Some(_) => Ok(end),
        None => Err(ArenaRefused::NoAddressLeft { base: x.base_addr(), len: x.length() }),
    }
}

/// **Handle `d` gave the one slot `x.1`**, and the handles `v.0` are now `v.1`: everything that the
/// arena keeps true holds for the longer list. `of`: the deployment and the session. `n`: the end
/// of all memory before and after.
proof fn lemma_slot_given<B: Backend>(
    v: (Seq<B>, Seq<B>),
    d: int,
    x: (Seq<DevRange>, DevRange),
    of: (Deployment, SessionId),
    n: (int, int),
)
    requires
        0 <= d < v.0.len() && v.1 == v.0.update(d, v.1[d]),
        forall|e: int| 0 <= e < v.0.len() ==> unused(#[trigger] v.0[e], of.0, of.1, x.0),
        v.1[d].wf() && v.1[d].view().usable && same_handle(v.0[d].view(), v.1[d].view()),
        v.1[d].view().log == v.0[d].view().log && v.1[d].view().maybe_in_flight
            == v.0[d].view().maybe_in_flight,
        v.1[d].view().host_given == v.0[d].view().host_given.push(x.1),
        all_apart(x.0) && apart_from(x.0, x.1) && count_given(v.0) == x.0.len(),
        ranges_below(x.0, n.0) && buffers_below(v.0, n.0) && n.0 <= n.1 && x.1.base() + x.1.len()
            <= n.1,
    ensures
        forall|e: int| 0 <= e < v.1.len() ==> unused(#[trigger] v.1[e], of.0, of.1, x.0.push(x.1)),
        all_apart(x.0.push(x.1)) && count_given(v.1) == x.0.push(x.1).len(),
        ranges_below(x.0.push(x.1), n.1) && buffers_below(v.1, n.1),
        same_devs(v.0, v.1),
{
    let given = x.0.push(x.1);
    lemma_count_update(v.0, d, v.1[d]);
    assert(all_apart(given)) by {
        reveal(all_apart);
        reveal(apart_from);
    }
    reveal(same_handle);
    assert forall|e: int| 0 <= e < v.1.len() implies unused(
        #[trigger] v.1[e],
        of.0,
        of.1,
        given,
    ) by {
        assert(unused(v.0[e], of.0, of.1, x.0));
        reveal(unused);
        lemma_unused_more(v.0[e], v.1[e], of.0, of.1, x.0, x.1);
    }
    lemma_slot_below(x.0, v.0, v.1, n, x.1);
    reveal(same_devs);
}

/// One more host range keeps all memory below the new end.
proof fn lemma_slot_below<B: Backend>(
    given: Seq<DevRange>,
    a: Seq<B>,
    b: Seq<B>,
    n: (int, int),
    x: DevRange,
)
    requires
        ranges_below(given, n.0) && buffers_below(a, n.0),
        n.0 <= n.1 && x.base() + x.len() <= n.1,
        a.len() == b.len(),
        forall|d: int| 0 <= d < a.len() ==> (#[trigger] b[d]).view().given == a[d].view().given,
    ensures
        ranges_below(given.push(x), n.1) && buffers_below(b, n.1),
{
    reveal(ranges_below);
    reveal(buffers_below);
    let t = given.push(x);
    assert forall|i: int| 0 <= i < t.len() implies (#[trigger] t[i]).base() + t[i].len() <= n.1 by {
        if i < given.len() {
            assert(t[i] == given[i]);
        }
    }
    assert forall|d: int, i: int| 0 <= d < b.len() && 0 <= i < b[d].view().given.len() implies (
    #[trigger] b[d].view().given[i]).1 + b[d].view().given[i].2 <= n.1 by {
        assert(b[d].view().given == a[d].view().given);
        assert(a[d].view().given[i].1 + a[d].view().given[i].2 <= n.0);
    }
}

/// One more buffer, `x.1` of handle `x.0`, does too.
proof fn lemma_buffer_below<B: Backend>(
    given: Seq<DevRange>,
    a: Seq<B>,
    b: Seq<B>,
    n: (int, int),
    x: (int, DevRange),
)
    requires
        ranges_below(given, n.0) && buffers_below(a, n.0),
        n.0 <= n.1 && x.1.base() + x.1.len() <= n.1,
        a.len() == b.len() && 0 <= x.0 < a.len(),
        forall|d: int|
            0 <= d < a.len() && d != x.0 ==> (#[trigger] b[d]).view().given == a[d].view().given,
        b[x.0].view().given == a[x.0].view().given.push(
            (x.1.device(), x.1.base() as int, x.1.len()),
        ),
    ensures
        ranges_below(given, n.1) && buffers_below(b, n.1),
{
    reveal(ranges_below);
    reveal(buffers_below);
    assert forall|d: int, i: int| 0 <= d < b.len() && 0 <= i < b[d].view().given.len() implies (
    #[trigger] b[d].view().given[i]).1 + b[d].view().given[i].2 <= n.1 by {
        if d != x.0 || i < a[d].view().given.len() {
            assert(b[d].view().given[i] == a[d].view().given[i]);
            assert(a[d].view().given[i].1 + a[d].view().given[i].2 <= n.0);
        }
    }
}

/// The handles are the same but for the host memory they gave.
// verus-lint: allow(no-new-open-spec): one forall over same_handle
#[verifier::opaque]
pub open spec fn same_devs<B: Backend>(a: Seq<B>, b: Seq<B>) -> bool {
    a.len() == b.len() && forall|d: int|
        0 <= d < a.len() ==> same_handle((#[trigger] a[d]).view(), (#[trigger] b[d]).view())
}

/// A handle's device id and every device buffer it gave.
type HandleGave = (DeviceId, Seq<(DeviceId, int, nat)>);

/// The handles and sides of a session: each handle's device id with the buffers it gave, and each
/// side's device id.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost type, which only proofs read"))]
ghost struct Members {
    /// The handles, in order.
    devs: Seq<HandleGave>,
    /// The hosts' sides, in order.
    hosts: Seq<DeviceId>,
}

/// The members `devs` and `hosts` are.
spec fn members<B: Backend>(devs: Seq<B>, hosts: Seq<HostSide>) -> Members {
    Members {
        devs: Seq::new(devs.len(), |d: int| (devs[d].view().device, devs[d].view().given)),
        hosts: Seq::new(hosts.len(), |h: int| hosts[h].host()),
    }
}

/// `devs` and `hosts` are all of `m`: none is left out, and none gave a device buffer since.
spec fn all_there<B: Backend>(m: Members, devs: Seq<B>, hosts: Seq<HostSide>) -> bool {
    let now = members(devs, hosts);
    now == m
}

/// **What a session's handles gave before its first submission.** Only `freeze` makes one.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, which only proofs read"))]
pub struct SealedArena {
    given: Ghost<Seq<DevRange>>,
    /// The handles and sides that `freeze` gave back.
    members: Ghost<Members>,
    sid: Ghost<SessionId>,
    /// Every device id that the session registered.
    registered: Ghost<ISet<u64>>,
    deployment: Ghost<Deployment>,
    /// Whether the copies have a queue of their own, as device initialization said.
    uses_copy_stream: bool,
    /// The bytes of the slots that are pinned, and the most that may be.
    pinned: Ghost<nat>,
    limit: Ghost<nat>,
}

impl SealedArena {
    #[verifier::type_invariant]
    closed spec fn inv(&self) -> bool {
        all_apart(self.given@) && self.pinned@ <= self.limit@
    }

    /// The invariant, for proofs that have the arena as a ghost value.
    pub closed spec fn wf(&self) -> bool {
        self.inv()
    }

    /// Every host range given at open.
    pub closed spec fn given(&self) -> Seq<DevRange> {
        self.given@
    }

    /// The session.
    pub closed spec fn sid(&self) -> SessionId {
        self.sid@
    }

    /// The bytes of host memory that the session pinned for its slots and its places in the host
    /// cache. It pins no more: `freeze` ended the giving.
    pub closed spec fn pinned(&self) -> nat {
        self.pinned@
    }

    /// The most bytes that it might pin, as `StartupArena::new` was told.
    pub closed spec fn limit(&self) -> nat {
        self.limit@
    }

    /// **No more is pinned than the limit.**
    pub proof fn lemma_pinned(&self)
        requires
            self.wf(),
        ensures
            self.pinned() <= self.limit(),
    {
    }

    /// The copies between a page and its place in the host's memory have a queue of their own in
    /// this session.
    pub closed spec fn uses_copy_stream(&self) -> bool {
        self.uses_copy_stream
    }

    /// `uses_copy_stream`, as running code.
    pub fn check_uses_copy_stream(&self) -> (r: bool)
        ensures
            r == self.uses_copy_stream(),
    {
        self.uses_copy_stream
    }

    /// Every device id that the session registered, for its GPUs and its hosts. There can be no
    /// more, since the registration had ended before.
    pub closed spec fn registered(&self) -> ISet<u64> {
        self.registered@
    }

    /// The deployment the handles were opened for.
    pub closed spec fn deployment(&self) -> Deployment {
        self.deployment@
    }

    /// `devs` and `hosts` are all of this session's, those of every device id that it registered
    /// (`every_registered_device`), so no log is left out. Nothing was submitted to them, and the
    /// host ranges that `devs` gave are the arena's, as many as it lists. A range asked for since
    /// is refused, also when it equals a listed one, and so is a device buffer asked for since. The
    /// owner of the logs requires this before its first call. It is no promise about later calls of
    /// `alloc_slot` or `alloc`: those take an [`AllocPermit`], which only an open arena makes.
    pub closed spec fn sealed_for<B: Backend>(&self, devs: Seq<B>, hosts: Seq<HostSide>) -> bool {
        &&& all_there(self.members@, devs, hosts)
        &&& every_registered_device(self.registered@, devs, hosts)
        &&& count_kept(devs, self.given@)
        &&& forall|d: int|
            0 <= d < devs.len() ==> unused(
                #[trigger] devs[d],
                self.deployment@,
                self.sid@,
                self.given@,
            )
        &&& forall|h: int| 0 <= h < hosts.len() ==> side_unused(#[trigger] hosts[h], self.sid@)
    }

    /// `sealed_for`, opened.
    pub proof fn lemma_sealed_for<B: Backend>(&self, devs: Seq<B>, hosts: Seq<HostSide>)
        requires
            self.sealed_for(devs, hosts),
        ensures
            every_registered_device(self.registered(), devs, hosts),
            forall|d: int|
                0 <= d < devs.len() ==> (#[trigger] devs[d]).wf() && devs[d].view().usable
                    && devs[d].view().log.len() == 0 && devs[d].view().maybe_in_flight.len() == 0
                    && devs[d].view().sid == self.sid(),
            forall|d: int|
                0 <= d < devs.len() ==> (#[trigger] devs[d]).view().deployment == self.deployment(),
            forall|d: int, i: int|
                0 <= d < devs.len() && 0 <= i < devs[d].view().host_given.len()
                    ==> self.given().contains(#[trigger] devs[d].view().host_given[i]),
            forall|h: int| 0 <= h < hosts.len() ==> side_unused(#[trigger] hosts[h], self.sid()),
    {
        reveal(unused);
    }

    /// The invariant holds of every arena the running code has.
    pub fn sealed(&self)
        ensures
            self.wf(),
    {
        proof {
            use_type_invariant(self);
        }
    }

    /// No two of the ranges share an offset, whatever handle and device id they are of.
    pub proof fn lemma_all_apart(&self)
        requires
            self.wf(),
        ensures
            all_apart(self.given()),
    {
    }
}

/// The step after device initialization, from only what `slot` and `freeze` promise: the handle of
/// a slot is usable with nothing submitted, the slot is this handle's, and the names begin above
/// it.
#[allow(dead_code, unused_variables, reason = "a check of promises: it is never called, and proofs read the arena it gets")]
fn opened_for_a_step<B: Backend>(a: StartupArena<B>, d: usize, host_id: u64, len: u64) -> (r:
    Result<(), ArenaRefusedAndClosed>)
    requires
        d < a.devs().len(),
        a.devs()[d as int].view().hosts.contains(DeviceId(host_id as nat)),
{
    let ghost sides = a.hosts();
    let (a, s) = a.slot(d, host_id, len, false)?;
    let x = a.freeze(false)?;
    proof {
        x.sealed.lemma_sealed_for(x.devs@, x.hosts@);
        reveal(same_devs);
        reveal(same_handle);
        reveal(ranges_below);
        let (b, v) = (x.devs@[d as int].view(), B::slot(&s));
        assert(x.sealed.given().last() == v.range);
        assert(x.devs@[d as int].wf() && b.usable && b.log.len() == 0 && b.maybe_in_flight.len()
            == 0);
        assert(v.on == (b.sid, b.device, b.number) && v.bytes.len() == v.range.len()
            && v.range.len() == len);
        assert(x.hosts@ == sides && x.names.sid() == b.sid);
        assert(v.range.base() + v.range.len() < x.names.start());
    }
    Ok(())
}

/// Control of `sealed_for`: if one of its handles gives one more slot, the handles are refused,
/// whatever the slot's range is, even a listed one, which another handle, or the same one after a
/// slot was freed, may give again.
proof fn lemma_late_slot<B: Backend>(
    arena: SealedArena,
    devs: Seq<B>,
    hosts: Seq<HostSide>,
    d: int,
    b: B,
)
    requires
        arena.sealed_for(devs, hosts),
        0 <= d < devs.len(),
        b.view().host_given.len() == devs[d].view().host_given.len() + 1,
    ensures
        !arena.sealed_for(devs.update(d, b), hosts),
{
    lemma_count_update(devs, d, b);
}

/// Control of `sealed_for`: so are the handles without the last one, though it gave no host range.
/// Its log would be in no run.
proof fn lemma_handle_left_out<B: Backend>(arena: SealedArena, devs: Seq<B>, hosts: Seq<HostSide>)
    requires
        arena.sealed_for(devs, hosts),
        devs.len() > 0 && devs.last().view().host_given.len() == 0,
    ensures
        !arena.sealed_for(devs.drop_last(), hosts),
{
    assert(members(devs, hosts).devs.len() == devs.len());
    assert(members(devs.drop_last(), hosts).devs.len() == devs.len() - 1);
}

/// Control of `sealed_for`: so are the sides without the last one, which may have filled a slot
/// since the freeze.
proof fn lemma_side_left_out<B: Backend>(arena: SealedArena, devs: Seq<B>, hosts: Seq<HostSide>)
    requires
        arena.sealed_for(devs, hosts),
        hosts.len() > 0,
    ensures
        !arena.sealed_for(devs, hosts.drop_last()),
{
    assert(members(devs, hosts).hosts.len() == hosts.len());
    assert(members(devs, hosts.drop_last()).hosts.len() == hosts.len() - 1);
}

/// Control of `sealed_for`: so is a handle that gave a device buffer since the freeze, which may
/// meet a name.
proof fn lemma_late_buffer<B: Backend>(
    arena: SealedArena,
    devs: Seq<B>,
    hosts: Seq<HostSide>,
    d: int,
    b: B,
)
    requires
        arena.sealed_for(devs, hosts),
        0 <= d < devs.len(),
        b.view().given.len() == devs[d].view().given.len() + 1,
    ensures
        !arena.sealed_for(devs.update(d, b), hosts),
{
    assert(members(devs, hosts).devs[d].1 == devs[d].view().given);
    assert(members(devs.update(d, b), hosts).devs[d].1 == b.view().given);
}

/// Control of `sealed_for`: so is a handle that something was submitted to.
proof fn lemma_submitted<B: Backend>(arena: SealedArena, b: B)
    requires
        b.view().log.len() > 0,
    ensures
        !arena.sealed_for(seq![b], Seq::empty()),
{
    reveal(unused);
    assert(seq![b][0] == b);
}

} // verus!
