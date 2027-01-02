//! The two rights of host work. A host unit writes through a [`FillSlot`]: its destination slot as
//! a value that can only be filled, with the right to fill it inside ([`HostExecPermit`]). Only
//! this crate makes the two, in the code that logs the fill (`HostSide::run_host_unit`). So a host
//! kernel of any crate can fill its own slot once, and can neither read what the slot held nor fill
//! another slot. A host read needs the right to read one slot ([`HostReadPermit`]), which only this
//! crate makes, in the code that logs the read (`HostSide::run_host_read`).
use crate::plugin::backend::Backend;
use crate::plugin::backend::DevRange;
#[cfg(verus_keep_ghost)]
use crate::plugin::backend::SlotView;
use coral_collections::parts::FillWhole;
use coral_spec::execution::memory::DeviceId;
use coral_spec::execution::run::SessionId;
use std::marker::PhantomData;
use vstd::prelude::*;

verus! {

/// **The right to fill one slot, once.** It is not `Clone`, a fill uses it up, and it lives no
/// longer than the borrow of its slot. So a backend that gets one cannot keep it for a fill that no
/// log shows:
///
/// ```compile_fail,E0521
/// use coral_runtime_plugin::plugin::fill::HostExecPermit;
/// fn keep(p: HostExecPermit<'_>, kept: &mut Vec<HostExecPermit<'static>>) {
///     kept.push(p);
/// }
/// ```
///
/// ```compile_fail,E0451
/// use coral_runtime_plugin::plugin::fill::HostExecPermit;
/// use vstd::prelude::Ghost;
/// let p = HostExecPermit { range: Ghost::assume_new(), on: Ghost::assume_new(), slot: std::marker::PhantomData };
/// ```
pub struct HostExecPermit<'a> {
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, which only proofs read"))]
    range: Ghost<DevRange>,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, which only proofs read"))]
    on: Ghost<(SessionId, DeviceId, nat)>,
    /// The borrow of the slot.
    slot: PhantomData<&'a ()>,
}

impl<'a> HostExecPermit<'a> {
    /// It is the right to fill slot `s`: the slot's host range, of the handle that made the slot.
    pub closed spec fn fills(&self, s: SlotView) -> bool {
        self.range@ == s.range && self.on@ == s.on
    }
}

/// **The right to read one slot, once.** `Backend::slot_read` uses it up. A slot in hand is not
/// enough:
///
/// ```compile_fail,E0061
/// use coral_runtime_plugin::plugin::backend::Backend;
/// fn unlogged<B: Backend>(s: &B::Slot) -> Vec<u8> {
///     B::slot_read(s)
/// }
/// ```
///
/// No other crate can make one, and in this crate `run_host_read` alone does (lint
/// `host-write-makers`), so the host reads a slot in the call that logs the read:
///
/// ```compile_fail,E0624
/// use coral_runtime_plugin::plugin::{backend::Backend, fill::HostReadPermit};
/// fn unlogged<B: Backend>(s: &B::Slot) -> Vec<u8> {
///     B::slot_read(HostReadPermit::of::<B>(s), s)
/// }
/// ```
///
/// ```compile_fail,E0451
/// use coral_runtime_plugin::plugin::{backend::Backend, fill::HostReadPermit};
/// use vstd::prelude::Ghost;
/// fn unlogged<B: Backend>(s: &B::Slot) -> Vec<u8> {
///     let p = HostReadPermit { range: Ghost::assume_new(), on: Ghost::assume_new(), slot: std::marker::PhantomData };
///     B::slot_read(p, s)
/// }
/// ```
///
/// It is not `Clone`, and it lives no longer than the borrow of its slot, so a backend that gets
/// one cannot use it twice or keep it:
///
/// ```compile_fail,E0382
/// use coral_runtime_plugin::plugin::{backend::Backend, fill::HostReadPermit};
/// fn twice<'a, B: Backend>(p: HostReadPermit<'a>, s: &'a B::Slot) {
///     let _ = B::slot_read(p, s);
///     let _ = B::slot_read(p, s);
/// }
/// ```
///
/// ```compile_fail,E0521
/// use coral_runtime_plugin::plugin::fill::HostReadPermit;
/// fn keep(p: HostReadPermit<'_>, kept: &mut Vec<HostReadPermit<'static>>) {
///     kept.push(p);
/// }
/// ```
///
/// A backend over another one hands on the permit it was given:
///
/// ```
/// use coral_runtime_plugin::plugin::{backend::Backend, fill::HostReadPermit};
/// fn once<'a, B: Backend>(p: HostReadPermit<'a>, s: &'a B::Slot) -> Vec<u8> {
///     B::slot_read(p, s)
/// }
/// ```
pub struct HostReadPermit<'a> {
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, which only proofs read"))]
    range: Ghost<DevRange>,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, which only proofs read"))]
    on: Ghost<(SessionId, DeviceId, nat)>,
    /// The borrow of the slot.
    slot: PhantomData<&'a ()>,
}

impl<'a> HostReadPermit<'a> {
    /// It is the right to read slot `s`: the slot's host range, of the handle that made the slot.
    pub closed spec fn reads(&self, s: SlotView) -> bool {
        self.range@ == s.range && self.on@ == s.on
    }

    /// The right to read `slot`, while it is borrowed.
    pub(super) fn of<B: Backend>(slot: &'a B::Slot) -> (p: HostReadPermit<'a>)
        ensures
            p.reads(B::slot(slot)),
    {
        HostReadPermit {
            range: Ghost(B::slot(slot).range),
            on: Ghost(B::slot(slot).on),
            slot: PhantomData,
        }
    }
}

/// **A slot that can only be filled.** It has no way to read the slot's bytes.
///
/// ```compile_fail,E0616
/// use coral_runtime_plugin::plugin::{backend::Backend, fill::{FillSlot, HostReadPermit}};
/// fn old_bytes<'a, B: Backend>(p: HostReadPermit<'a>, d: &'a FillSlot<'a, B>) -> Vec<u8> {
///     B::slot_read(p, d.slot)
/// }
/// ```
///
/// ```compile_fail,E0382
/// use coral_runtime_plugin::plugin::{backend::Backend, fill::FillSlot};
/// fn twice<B: Backend>(d: FillSlot<'_, B>) {
///     d.fill(&[1]);
///     d.fill(&[2]);
/// }
/// ```
///
/// No other crate can make one, and in this crate `run_host_unit` alone does (lint
/// `host-write-makers`), so a host kernel runs from the call that logs it. A slot in hand is not
/// enough:
///
/// ```compile_fail,E0624
/// use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
/// use coral_runtime_plugin::plugin::{fill::FillSlot, host_sources::LiveHostSlice};
/// use vstd::prelude::Ghost;
/// fn unlogged<B: Backend, K: HostKernel<B>>(b: &B, k: &K, u: &K::Unit, from: &LiveHostSlice<'_>, mut slot: B::Slot) {
///     k.run(b, u, from, Ghost::assume_new(), FillSlot::of(&mut slot));
/// }
/// ```
///
/// Any crate can fill the slot it was given:
///
/// ```
/// use coral_runtime_plugin::plugin::{backend::Backend, fill::FillSlot};
/// fn once<B: Backend>(d: FillSlot<'_, B>) {
///     d.fill(&[1]);
/// }
/// ```
pub struct FillSlot<'a, B: Backend> {
    slot: &'a mut B::Slot,
    permit: HostExecPermit<'a>,
}

impl<'a, B: Backend> FillSlot<'a, B> {
    /// The permit is this slot's.
    #[verifier::type_invariant]
    closed spec fn inv(&self) -> bool {
        self.permit.fills(B::slot(&*self.slot))
    }

    /// The slot as it is given.
    pub closed spec fn now(&self) -> SlotView {
        B::slot(&*self.slot)
    }

    /// The slot as its owner gets it back. Whoever holds this value last decides that, so `run` and
    /// `fill` promise it.
    #[verifier::prophetic]
    pub closed spec fn end(&self) -> SlotView {
        B::slot(&*final(self.slot))
    }

    /// `slot`, to be filled once.
    pub(super) fn of(slot: &'a mut B::Slot) -> (f: FillSlot<'a, B>)
        ensures
            f.now() == B::slot(old(slot)),
            f.end() == B::slot(final(slot)),
    {
        let permit = HostExecPermit {
            range: Ghost(B::slot(&*slot).range),
            on: Ghost(B::slot(&*slot).on),
            slot: PhantomData,
        };
        FillSlot { slot, permit }
    }

    /// The slot's host range.
    pub fn range(&self) -> (r: DevRange)
        ensures
            r == self.now().range,
    {
        B::slot_range(&*self.slot)
    }

    /// Fills the whole slot with `bytes`. It is the slot that was given: same device, range and
    /// handle.
    pub fn fill(self, bytes: &[u8])
        requires
            bytes@.len() == self.now().bytes.len(),
        ensures
            self.end() == (SlotView {
                device: self.now().device,
                range: self.now().range,
                bytes: bytes@,
                holds: None,
                on: self.now().on,
                one_copy: self.now().one_copy,
                came_id: self.now().came_id,
            }),
    {
        proof {
            use_type_invariant(&self);
        }
        // Taken apart first: Verus refuses a `&mut` place inside a value with a type invariant as
        // an argument.
        let FillSlot { slot: to, permit: right } = self;
        B::fill_slot(right, to, bytes)
    }

    /// Lets `work` fill the whole slot, where the backend can without a copy of the bytes beside
    /// it. It is the slot that was given: same device, range and handle. `len`: how many bytes it
    /// has.
    pub fn fill_by<W: FillWhole>(self, len: usize, work: &W)
        requires
            self.now().bytes.len() == len,
            work.takes(len as int),
        ensures
            self.end() == (SlotView {
                device: self.now().device,
                range: self.now().range,
                bytes: self.end().bytes,
                holds: None,
                on: self.now().on,
                one_copy: self.now().one_copy,
                came_id: self.now().came_id,
            }),
            self.end().bytes.len() == self.now().bytes.len(),
            work.made(self.end().bytes),
    {
        proof {
            use_type_invariant(&self);
        }
        let FillSlot { slot: to, permit: right } = self;
        B::fill_slot_by(right, to, len, work)
    }
}

} // verus!
