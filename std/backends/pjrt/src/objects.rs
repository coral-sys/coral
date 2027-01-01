//! **What the driver hands out**: programs, arrays, events and read-backs. Each holds one object of
//! the library, and with it what the driver knows of that object.
use coral_driver_pjrt::library::{Pjrt, PluginCalls};
#[cfg(verus_keep_ghost)]
use coral_driver_pjrt::library::rows_are_replicas;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::arrays::*;
use coral_backend_compiled_driver::arrays::{ArrayType, HoldsBytes, ProgramSignature};
use coral_backend_compiled_model::calls::ChipBytes;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
use vstd::prelude::*;
use vstd::resource::map::GhostPersistentPointsTo;

use crate::told::CallAt;

mod checks;
mod device;
mod driver;
mod kinds;
pub use device::Questions;
pub use driver::TpuDriver;
#[cfg(verus_keep_ghost)]
pub use kinds::target_of;
#[cfg(test)]
mod tests;

verus! {

/// A loaded program, with what it takes and gives.
pub struct TpuProgram<L: PluginCalls = Pjrt> {
    executable: L::Program,
    signature: ProgramSignature,
    /// The places of the inputs that are lent.
    lent: Vec<i64>,
    /// The number of the client that loaded it.
    client: u64,
    /// The places of its devices in the library's list.
    places: Vec<usize>,
    /// Its number among the programs that its driver loaded.
    number: usize,
}

impl<L: PluginCalls> TpuProgram<L> {
    /// It runs on its places, and gives what its signature says.
    #[verifier::type_invariant]
    closed spec fn as_loaded(&self) -> bool {
        &&& L::places(&self.executable) == self.places@.map_values(|n: usize| n as int)
        &&& L::output_kinds(&self.executable) == self.signature.kinds().outputs
        &&& L::client_of_program(&self.executable) == self.client
        &&& rows_are_replicas(L::replicas(&self.executable), self.places@.len() as int)
    }
}

/// One chip's array.
pub struct TpuArray<L: PluginCalls = Pjrt> {
    buffer: L::Buffer,
    /// Its chip, in the programs' order.
    chip: usize,
    /// The number of its client.
    client: u64,
    /// That chip's place in the library's list.
    place: usize,
    of: ArrayType,
}

impl<L: PluginCalls> TpuArray<L> {
    /// The library's buffer is what the driver says of it.
    #[verifier::type_invariant]
    closed spec fn as_made(&self) -> bool {
        let b = self.buffer.holds();
        L::client_of(&self.buffer) == self.client && b.chip == self.place && b.kind
            == self.of.kind() && b.bytes.len() == size_of(b.kind)
    }
}

impl<L: PluginCalls> HoldsBytes for TpuArray<L> {
    closed spec fn holds(&self) -> ChipBytes {
        ChipBytes { chip: self.chip as int, kind: self.of.kind(), bytes: self.buffer.holds().bytes }
    }
}

/// Events of the library, which are destroyed with this list. An event only tells of the device's
/// work and holds none of its memory. `ProgramDriver` has no call for it, and each step makes one
/// for each chip.
pub(crate) struct LibraryEvents<L: PluginCalls> {
    list: Vec<L::Event>,
}

/// The end of an execution on every chip, or of one copy.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, read by Verus only"))]
pub struct TpuEvent<L: PluginCalls = Pjrt> {
    all: LibraryEvents<L>,
    /// Which call of which device it is.
    mark: Tracked<GhostPersistentPointsTo<int, CallAt>>,
}

impl<L: PluginCalls> TpuEvent<L> {
    /// It has the event of every part of its call.
    #[verifier::type_invariant]
    closed spec fn whole(&self) -> bool {
        let at = self.mark@@.1;
        &&& self.all.list@.len() == at.parts
        &&& forall|c: int|
            0 <= c < self.all.list@.len() ==> L::made_by(#[trigger] &self.all.list@[c]) == at.client
                && L::part(&self.all.list@[c]) == (at.call, c)
    }
}

/// Host memory that a read-back fills.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, read by Verus only"))]
pub struct TpuReading<L: PluginCalls = Pjrt> {
    read: L::Reading,
    /// Which call of which device fills it.
    mark: Tracked<GhostPersistentPointsTo<int, CallAt>>,
}

impl<L: PluginCalls> TpuReading<L> {
    /// Its call is the one that fills the library's reading.
    #[verifier::type_invariant]
    closed spec fn of_its_call(&self) -> bool {
        let at = self.mark@@.1;
        L::read_on(&self.read) == at.client && L::read_by(&self.read) == at.call
    }
}

} // verus!
impl<L: PluginCalls> Drop for LibraryEvents<L> {
    fn drop(&mut self) {
        for event in self.list.drain(..) {
            // Nothing is lost but the event's own few bytes, and nobody is left to tell.
            L::forget(event).ok();
        }
    }
}
