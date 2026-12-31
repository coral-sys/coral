//! The right to ask a device handle for memory ([`AllocPermit`]). This module is private to the
//! arena, and so are the two functions that make a permit: by type,
//! [`StartupArena`](super::StartupArena) alone asks a handle for memory.
use super::HostGiven;
use crate::plugin::backend::HandleView;
use coral_spec::execution::memory::DeviceId;
use coral_spec::execution::run::SessionId;
use std::marker::PhantomData;
use vstd::prelude::*;

verus! {

/// What a permit is for.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost type, which only proofs read"))]
ghost enum Asked {
    /// A device buffer of so many bytes.
    Buffer(nat),
    /// A slot on a host, of so many bytes.
    Slot(DeviceId, nat),
}

/// **The right to ask one handle for memory, once**: for one device buffer or one slot, of the
/// length and, for a slot, the host device id it names. `Backend::alloc` and `Backend::alloc_slot`
/// use it up. A handle alone is not enough:
///
/// ```compile_fail,E0061
/// use coral_runtime_plugin::plugin::backend::Backend;
/// fn late<B: Backend>(b: &mut B) {
///     let _ = b.alloc_slot(0, 16, false);
/// }
/// ```
///
/// Only the arena makes one; no other code can, in this crate or another:
///
/// ```compile_fail,E0451
/// use coral_runtime_plugin::plugin::{arena::AllocPermit, backend::Backend};
/// use vstd::prelude::Ghost;
/// fn late<B: Backend>(b: &mut B) {
///     let p = AllocPermit { on: Ghost::assume_new(), asked: Ghost::assume_new(), alike: 0, arena: std::marker::PhantomData };
///     let _ = b.alloc(p, 16);
/// }
/// ```
///
/// ```compile_fail,E0624
/// use coral_runtime_plugin::plugin::{arena::{AllocPermit, HostGiven}, backend::Backend};
/// use vstd::prelude::Ghost;
/// fn late<B: Backend>(b: &mut B) {
///     let _ = b.alloc(AllocPermit::buffer(&HostGiven::none(1), Ghost::assume_new(), 16, 0), 16);
/// }
/// ```
///
/// It is not `Clone`, and it lives no longer than the arena's call, so a backend that gets one
/// cannot use it twice or keep it:
///
/// ```compile_fail,E0382
/// use coral_runtime_plugin::plugin::{arena::AllocPermit, backend::Backend};
/// fn twice<B: Backend>(b: &mut B, p: AllocPermit<'_>) {
///     let _ = b.alloc(p, 16);
///     let _ = b.alloc(p, 16);
/// }
/// ```
///
/// ```compile_fail,E0521
/// use coral_runtime_plugin::plugin::arena::AllocPermit;
/// fn keep(p: AllocPermit<'_>, kept: &mut Vec<AllocPermit<'static>>) {
///     kept.push(p);
/// }
/// ```
///
/// A backend over another one hands on the permit it was given:
///
/// ```
/// use coral_runtime_plugin::plugin::{arena::AllocPermit, backend::Backend};
/// fn once<B: Backend>(b: &mut B, p: AllocPermit<'_>) {
///     let _ = b.alloc(p, 16);
/// }
/// ```
pub struct AllocPermit<'a> {
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, which only proofs read"))]
    on: Ghost<(SessionId, DeviceId, nat)>,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, which only proofs read"))]
    asked: Ghost<Asked>,
    /// How many buffers alike are still asked for (`alike`).
    alike: u64,
    /// The borrow of the arena's list of what it gave.
    arena: PhantomData<&'a ()>,
}

impl<'a> AllocPermit<'a> {
    /// It is the right to ask handle `v` for a device buffer of `len` bytes.
    pub closed spec fn for_buffer(&self, v: HandleView, len: nat) -> bool {
        self.on@ == (v.sid, v.device, v.number) && self.asked@ == Asked::Buffer(len)
    }

    /// It is the right to ask handle `v` for a slot of `len` bytes on host `device_id`.
    pub closed spec fn for_slot(&self, v: HandleView, host_id: DeviceId, len: nat) -> bool {
        self.on@ == (v.sid, v.device, v.number) && self.asked@ == Asked::Slot(host_id, len)
    }

    /// **How many buffers alike the start still asks this handle for**, this one among them: of one
    /// length, and copied together between the GPU and the host's memory, as the stores of a page
    /// are, one a layer. 0: this one is by itself. A hint alone, on which nothing proved rests: a
    /// backend may lay them side by side, so that one call moves them.
    pub fn alike(&self) -> (n: u64) {
        self.alike
    }

    /// The right to ask handle `v` for one buffer, while the arena's list `given` is borrowed.
    /// `alike`: as [`Self::alike`].
    pub(super) fn buffer(given: &'a HostGiven, v: Ghost<HandleView>, len: u64, alike: u64) -> (p:
        AllocPermit<'a>)
        ensures
            p.for_buffer(v@, len as nat),
    {
        let _ = given;
        AllocPermit {
            on: Ghost((v@.sid, v@.device, v@.number)),
            asked: Ghost(Asked::Buffer(len as nat)),
            alike,
            arena: PhantomData,
        }
    }

    /// The right to ask handle `v` for one slot on host `device_id`, while the arena's list `given`
    /// is borrowed.
    pub(super) fn slot(given: &'a HostGiven, v: Ghost<HandleView>, host_id: u64, len: u64) -> (p:
        AllocPermit<'a>)
        ensures
            p.for_slot(v@, DeviceId(host_id as nat), len as nat),
    {
        let _ = given;
        AllocPermit {
            on: Ghost((v@.sid, v@.device, v@.number)),
            asked: Ghost(Asked::Slot(DeviceId(host_id as nat), len as nat)),
            alike: 0,
            arena: PhantomData,
        }
    }
}

} // verus!
