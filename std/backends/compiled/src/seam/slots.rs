//! **Memory and staging slots.** An allocation is a range of names, and the device is not asked for
//! it. A slot is a block of the host's memory, with an address that no other slot of the handle has
//! ([`HostSlots`]).
use super::words;
use super::words::fault;
use super::CompiledDevice;
#[cfg(verus_keep_ghost)]
use crate::own::view::OwnerView;
use coral_backend_compiled_driver::driver::ProgramDriver;
use coral_runtime_plugin::plugin::arena::AllocPermit;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{
    apart_from_other_devices, apart_given, behind_copy, kept, same_handle, HandleView, SlotView,
};
use coral_runtime_plugin::plugin::backend::{DevRange, DeviceMemory, Fault, FaultKind};
use coral_runtime_plugin::plugin::fill::{HostExecPermit, HostReadPermit};
use coral_spec::execution::memory::{Addr, DeviceId};
use coral_spec::execution::run::{EventRef, SessionId};
use vstd::prelude::*;

verus! {

/// Every slot begins at a multiple of this.
const SLOT_ALIGN: u64 = 256;

/// The first address of the host's memory that this device gives a slot.
pub(super) const HOST_FIRST: u64 = 0x100_0000_0000;

/// The first address behind `len` bytes from `host` on that a slot can have.
fn next_slot(host: u64, len: u64) -> (r: Option<u64>)
    ensures
        r matches Some(end) ==> host + len <= end,
{
    let end = host.checked_add(len)?;
    let over = end % SLOT_ALIGN;
    if over == 0 {
        Some(end)
    } else {
        end.checked_add(SLOT_ALIGN - over)
    }
}

/// **The host's addresses that one handle gives to its slots.** The first one that no slot has only
/// rises, so no slot, freed or not, ever has a byte at an address of another, on whichever host.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, read only by specifications"))]
pub(super) struct HostSlots {
    next: u64,
    given: Ghost<Seq<DevRange>>,
    live: Ghost<ISet<Addr>>,
}

impl HostSlots {
    /// Every range that was given, freed ones too, in order.
    pub(super) closed spec fn given(&self) -> Seq<DevRange> {
        self.given@
    }

    /// The bytes of the slots that were given and not freed.
    pub(super) closed spec fn live(&self) -> ISet<Addr> {
        self.live@
    }

    /// Everything that was given lies below the next address.
    #[verifier::opaque]
    pub(super) closed spec fn wf(&self) -> bool {
        &&& forall|i: int|
            0 <= i < self.given@.len() ==> (#[trigger] self.given@[i]).base() + self.given@[i].len()
                <= self.next
        &&& forall|a: Addr| #[trigger] self.live@.contains(a) ==> a.offset < self.next
    }

    /// No slot yet.
    pub(super) fn new() -> (r: Self)
        ensures
            r.wf(),
            r.given() == Seq::<DevRange>::empty(),
            r.live() == ISet::<Addr>::empty(),
    {
        proof {
            reveal(HostSlots::wf);
        }
        HostSlots { next: HOST_FIRST, given: Ghost(Seq::empty()), live: Ghost(ISet::empty()) }
    }

    /// A range of `len` bytes on host `host`. `None`: the host has no more addresses for this
    /// device.
    pub(super) fn take(&mut self, host: u64, len: u64) -> (r: Option<DevRange>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            r is None ==> *final(self) == *old(self),
            r matches Some(range) ==> {
                &&& range.device() == DeviceId(host as nat) && range.len() == len
                &&& final(self).given() == old(self).given().push(range)
                &&& final(self).live() == old(self).live().union(range.addrs())
                &&& apart_from_other_devices(old(self).given(), range)
                &&& range.addrs().disjoint(old(self).live())
                &&& forall|a: Addr| #[trigger]
                    old(self).live().contains(a) ==> !(range.base() <= a.offset < range.base()
                        + range.len())
            },
    {
        let end = next_slot(self.next, len)?;
        let range = DevRange::new(host, self.next, len);
        proof {
            reveal(HostSlots::wf);
            reveal(apart_from_other_devices);
        }
        self.next = end;
        self.given = Ghost(self.given@.push(range));
        self.live = Ghost(self.live@.union(range.addrs()));
        Some(range)
    }

    /// The bytes of a slot that is given back are live no more. Its addresses stay used.
    pub(super) fn give_back(&mut self, range: &DevRange)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).given() == old(self).given(),
            final(self).live() == old(self).live().difference(range.addrs()),
    {
        proof {
            reveal(HostSlots::wf);
        }
        self.live = Ghost(self.live@.difference(range.addrs()));
    }
}

/// Whose a slot is, and which readback filled it.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read only by specifications"))]
pub(super) ghost struct SlotOf {
    /// The session of the handle that made it.
    pub(super) sid: SessionId,
    /// The device of that handle.
    pub(super) device: DeviceId,
    /// The readback that filled it, if one did and nothing wrote it since.
    pub(super) holds: Option<EventRef>,
    /// The place of that readback in the device's story.
    pub(super) entry: Option<int>,
}

/// A block of the host's memory.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, read only by specifications"))]
pub struct CompiledSlot {
    /// The number of the handle that made it.
    pub(super) handle: u64,
    pub(super) range: DevRange,
    pub(super) one_copy: bool,
    /// Empty once the one copy of a slot for one copy took them.
    pub(super) bytes: Vec<u8>,
    pub(super) of: Ghost<SlotOf>,
}

/// The first `len` of `bytes`, and zeros behind them.
// verus-lint: allow(bytes): what a slot holds
// verus-lint: allow(no-new-open-spec): the bytes of a slot, which each file that hands one over has to see
pub(super) open spec fn filled_up(bytes: Seq<u8>, len: nat) -> Seq<u8> {
    Seq::new(
        len,
        |i: int|
            if i < bytes.len() {
                bytes[i]
            } else {
                0u8
            },
    )
}

/// `bytes`, cut or filled up with zeros to `len` of them.
fn fill_up(mut bytes: Vec<u8>, len: usize) -> (r: Vec<u8>)
    ensures
        r@ == filled_up(bytes@, len as nat),
{
    let ghost had = bytes@;
    bytes.resize(len, 0);
    proof {
        if had.len() < len {
            assert forall|i: int| 0 <= i < had.len() implies bytes@[i] == had[i] by {
                assert(bytes@.subrange(0, had.len() as int)[i] == had[i]);
            }
        }
        assert(bytes@ =~= filled_up(had, len as nat));
    }
    bytes
}

impl CompiledSlot {
    /// What it is, for the traits.
    // verus-lint: allow(no-new-open-spec): the files of the device that fill a slot or give it back read it
    pub(super) open(super) spec fn is(&self) -> SlotView {
        let of = self.of@;
        SlotView {
            device: of.device,
            range: self.range,
            bytes: filled_up(self.bytes@, (self.range.len() as usize) as nat),
            holds: of.holds,
            on: (of.sid, of.device, self.handle as nat),
            one_copy: self.one_copy,
        }
    }

    /// Its bytes: zeros where nobody says what they are.
    pub(super) fn all_bytes(&self) -> (r: Vec<u8>)
        ensures
            r@ == self.is().bytes,
    {
        let bytes = self.bytes.clone();
        assert(bytes@ =~= self.bytes@);
        fill_up(bytes, self.range.length() as usize)
    }

    /// The host writes all its bytes. No readback filled it then.
    pub(super) fn fill(&mut self, bytes: &[u8])
        requires
            bytes@.len() == old(self).is().bytes.len(),
        ensures
            final(self).is() == (SlotView { bytes: bytes@, holds: None, ..old(self).is() }),
    {
        self.bytes.clear();
        self.bytes.extend_from_slice(bytes);
        self.of = Ghost(SlotOf { holds: None, entry: None, ..self.of@ });
        proof {
            assert(self.bytes@ =~= bytes@);
            assert(self.is().bytes =~= bytes@);
        }
    }

    /// Its bytes for a copy. Of a slot for one copy they are the bytes themselves.
    pub(super) fn give_bytes(&mut self) -> (r: Vec<u8>)
        ensures
            r@ == old(self).is().bytes,
            behind_copy(old(self).is(), final(self).is()),
            final(self).of == old(self).of,
    {
        if !self.one_copy {
            return self.all_bytes();
        }
        let mut bytes = Vec::new();
        core::mem::swap(&mut self.bytes, &mut bytes);
        fill_up(bytes, self.range.length() as usize)
    }
}

/// **The memory that the records say was given is that of the map**, in its order.
#[verifier::opaque]
pub(super) closed spec fn grants_tell(
    given: Seq<(DeviceId, int, nat)>,
    dev: DeviceId,
    allocations: Seq<(int, int)>,
) -> bool {
    &&& given.len() == allocations.len()
    &&& forall|i: int| 0 <= i < given.len() ==> (#[trigger] given[i]).0 == dev
    &&& forall|i: int| 0 <= i < given.len() ==> (#[trigger] given[i]).1 == allocations[i].0
    &&& forall|i: int| 0 <= i < given.len() ==> (#[trigger] given[i]).2 == allocations[i].1
}

/// A device that was given nothing.
pub(super) proof fn lemma_nothing_given(dev: DeviceId)
    ensures
        grants_tell(Seq::empty(), dev, Seq::empty()),
{
    reveal(grants_tell);
}

/// A new range behind all that the map gave is apart from all that the records say, and both lists
/// go on.
pub(super) proof fn lemma_one_more_given(
    given: Seq<(DeviceId, int, nat)>,
    allocations: Seq<(int, int)>,
    d: DevRange,
)
    requires
        grants_tell(given, d.device(), allocations),
        forall|i: int|
            0 <= i < allocations.len() ==> (#[trigger] allocations[i]).0 + allocations[i].1
                <= d.base(),
    ensures
        apart_given(given, d),
        grants_tell(
            given.push((d.device(), d.base() as int, d.len())),
            d.device(),
            allocations.push((d.base() as int, d.len() as int)),
        ),
{
    reveal(grants_tell);
    reveal(apart_given);
    assert forall|i: int| 0 <= i < given.len() implies d.len() == 0 || (#[trigger] given[i]).2 == 0
        || given[i].1 + given[i].2 <= d.base() || d.base() + d.len() <= given[i].1 by {
        assert(allocations[i].0 + allocations[i].1 <= d.base());
    }
    let (g, a) = ((d.device(), d.base() as int, d.len()), (d.base() as int, d.len() as int));
    let (given2, allocations2) = (given.push(g), allocations.push(a));
    let n = given.len() as int;
    assert(given2.len() == n + 1 && allocations2.len() == n + 1);
    assert(given2[n] == g && allocations2[n] == a);
    assert forall|i: int| 0 <= i < n implies #[trigger] given2[i] == given[i] && allocations2[i]
        == allocations[i] by {}
    assert(forall|i: int| 0 <= i < given2.len() ==> (#[trigger] given2[i]).0 == d.device());
    assert(forall|i: int| 0 <= i < given2.len() ==> (#[trigger] given2[i]).1 == allocations2[i].0);
    assert(forall|i: int| 0 <= i < given2.len() ==> (#[trigger] given2[i]).2 == allocations2[i].1);
    assert(grants_tell(given2, d.device(), allocations2));
}

impl<D: ProgramDriver> CompiledDevice<D> {
    /// **A handle that is as `before` but for its slots, its records of memory and whether it is
    /// usable** speaks for the device as that one did.
    proof fn lemma_speaks_on(&self, before: Self)
        requires
            before.handle_wf(),
            self.on_record(),
            self.ended == before.ended && self.story == before.story,
            self.programs == before.programs && self.notes == before.notes,
            self.memory.told().laid == before.memory.told().laid,
            forall|o: OwnerView, dev: DeviceId| #[trigger]
                before.memory.wf(o, dev) ==> self.memory.wf(o, dev),
        ensures
            self.handle_wf(),
    {
        reveal(CompiledDevice::handle_wf);
        reveal(CompiledDevice::speaks);
        self.memory.lemma_mem();
        before.memory.lemma_mem();
    }

    /// The handle takes no more work.
    pub(super) fn set_unusable(&mut self)
        requires
            old(self).handle_wf(),
        ensures
            final(self).handle_wf(),
            final(self).hv() == (HandleView { usable: false, ..old(self).hv() }),
    {
        let ghost before = *self;
        self.usable = false;
        proof {
            reveal(CompiledDevice::handle_wf);
            reveal(CompiledDevice::on_record);
            self.lemma_speaks_on(before);
        }
    }

    /// An allocation that failed: the session cannot go on.
    fn no_room(&mut self, why: &'static str) -> (f: Fault)
        requires
            old(self).handle_wf(),
        ensures
            final(self).handle_wf(),
            final(self).hv() == (HandleView { usable: false, ..old(self).hv() }),
            f.kind is Device,
    {
        self.set_unusable();
        fault(FaultKind::Device, why)
    }
}

impl<D: ProgramDriver> DeviceMemory for CompiledDevice<D> {
    fn alloc(&mut self, _permit: AllocPermit<'_>, len: u64) -> (r: Result<DevRange, Fault>) {
        let ghost before = *self;
        proof {
            reveal(kept);
            reveal(same_handle);
            reveal(CompiledDevice::handle_wf);
            reveal(CompiledDevice::on_record);
        }
        let Some(base) = self.memory.alloc(len) else {
            proof {
                self.lemma_speaks_on(before);
            }
            return Err(self.no_room(words::FULL));
        };
        let d = DevRange::new(self.row, base, len);
        self.note_grant(base, len);
        proof {
            lemma_one_more_given(before.grants.given(), before.memory.told().map.allocations, d);
            self.lemma_speaks_on(before);
        }
        Ok(d)
    }

    /// A slot's bytes are zeros until somebody writes them. One for one copy takes its memory with
    /// each fill.
    fn alloc_slot(&mut self, _permit: AllocPermit<'_>, host: u64, len: u64, one_copy: bool) -> (r:
        Result<CompiledSlot, Fault>) {
        let ghost before = *self;
        proof {
            reveal(same_handle);
            reveal(CompiledDevice::handle_wf);
            reveal(CompiledDevice::on_record);
        }
        if len > usize::MAX as u64 {
            return Err(self.no_room(words::HOST_FULL));
        }
        let Some(range) = self.slots.take(host, len) else {
            return Err(self.no_room(words::HOST_FULL));
        };
        proof {
            self.lemma_speaks_on(before);
        }
        let bytes = if one_copy {
            Vec::new()
        } else {
            vec![0u8; len as usize]
        };
        let of = Ghost(
            SlotOf {
                sid: self.born@.sid,
                device: DeviceId(self.row as nat),
                holds: None,
                entry: None,
            },
        );
        Ok(CompiledSlot { handle: self.handle, range, one_copy, bytes, of })
    }

    fn free_slot(&mut self, s: CompiledSlot) {
        let ghost before = *self;
        proof {
            reveal(same_handle);
            reveal(CompiledDevice::handle_wf);
            reveal(CompiledDevice::on_record);
        }
        self.slots.give_back(&s.range);
        proof {
            self.lemma_speaks_on(before);
        }
    }

    fn fill_slot<'a>(_permit: HostExecPermit<'a>, s: &'a mut CompiledSlot, bytes: &[u8]) {
        s.fill(bytes);
    }

    fn slot_read<'a>(_permit: HostReadPermit<'a>, s: &'a CompiledSlot) -> (v: Vec<u8>) {
        s.all_bytes()
    }

    fn slot_range(s: &CompiledSlot) -> (r: DevRange) {
        s.range
    }
}

} // verus!
