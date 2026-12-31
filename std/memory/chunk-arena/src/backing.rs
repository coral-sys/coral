//! **What a driver does with mapped memory** ([`MemoryBacking`]): it reserves addresses, makes
//! pieces of device memory of one size, and puts a piece at an address. Every implementation of it
//! is trusted. A GPU whose driver cannot map memory uses memory that is allocated once.
pub use super::refused::ChunkSizeRefused;
use vstd::prelude::*;

verus! {

/// What the driver has mapped, for the proof. A **chunk** is one piece of device memory, and a
/// **place** is an address where one may stand.
pub ghost struct MappedMemory {
    /// The bytes of each chunk.
    pub chunk_bytes: nat,
    /// How many chunks were made. They are numbered from 0.
    pub chunks: nat,
    /// The address of each place that was reserved.
    pub places: Set<int>,
    /// Which chunk stands at a place.
    pub at: Map<int, int>,
}

impl MappedMemory {
    /// `at` is the address of a place, a chunk stands there, and `a` lies in it.
    // verus-lint: allow(no-new-open-spec): the driver's word for an address in a mapped chunk
    pub open spec fn covers(self, at: int, a: int) -> bool {
        self.at.contains_key(at) && at <= a < at + self.chunk_bytes
    }

    /// Address `a` leads to byte `byte` of chunk `chunk`.
    #[verifier::opaque]
    pub open spec fn leads(self, a: int, chunk: int, byte: int) -> bool {
        exists|at: int| #[trigger] self.covers(at, a) && self.at[at] == chunk && byte == a - at
    }

    /// There is memory at address `a`.
    #[verifier::opaque]
    pub open spec fn has_memory(self, a: int) -> bool {
        exists|at: int| self.covers(at, a)
    }
}

/// Two places have no byte in common.
// verus-lint: allow(no-new-open-spec): two ranges of one length
pub open spec fn places_apart(a: int, b: int, bytes: nat) -> bool {
    a + bytes <= b || b + bytes <= a
}

/// **The driver's calls for mapped memory of one device, or of several that hold the same.** A call
/// that fails changes nothing, and answers with the driver's own number.
pub trait MemoryBacking: Sized {
    /// What is mapped.
    spec fn mapped(&self) -> MappedMemory;

    /// The bytes of a chunk.
    fn chunk_bytes(&self) -> (n: u64)
        ensures
            n == self.mapped().chunk_bytes && n > 0,
    ;

    /// Reserve addresses for `places` places, one after the other. Nothing is mapped there.
    fn reserve(&mut self, places: u32) -> (r: Result<u64, i32>)
        requires
            places > 0,
        ensures
            r is Err ==> final(self).mapped() == old(self).mapped(),
            r matches Ok(base) ==> {
                let m = old(self).mapped();
                &&& base + places * m.chunk_bytes <= u64::MAX
                &&& final(self).mapped() == MappedMemory {
                    places: final(self).mapped().places,
                    ..m
                }
                &&& forall|a: int| #[trigger]
                    final(self).mapped().places.contains(a) <==> m.places.contains(a) || exists|
                        i: int,
                    |
                        0 <= i < places && a == #[trigger] place_at(base as int, i, m.chunk_bytes)
                &&& forall|a: int, i: int| #[trigger]
                    m.places.contains(a) && 0 <= i < places ==> places_apart(
                        a,
                        #[trigger] place_at(base as int, i, m.chunk_bytes),
                        m.chunk_bytes,
                    )
            },
    ;

    /// Make one more chunk. It is mapped nowhere, and it shares no byte with another one.
    fn create(&mut self) -> (r: Result<(), i32>)
        ensures
            r is Err ==> final(self).mapped() == old(self).mapped(),
            r is Ok ==> final(self).mapped() == (MappedMemory {
                chunks: old(self).mapped().chunks + 1,
                ..old(self).mapped()
            }),
    ;

    /// Put chunk `chunk` at the place at address `at`. The chunk stands nowhere, and the place is
    /// empty. **Nothing on the device touches the chunk or these addresses any more**: the last
    /// launch that did, `last_use`, a launch of kernels or a copy, is over with all before it.
    fn map(
        &mut self,
        at: u64,
        chunk: u32,
        Ghost(last_use): Ghost<nat>,
        Ghost(over): Ghost<nat>,
    ) -> (r: Result<(), i32>)
        requires
            old(self).mapped().places.contains(at as int) && !old(self).mapped().at.contains_key(
                at as int,
            ),
            chunk < old(self).mapped().chunks,
            forall|a: int| #[trigger]
                old(self).mapped().at.contains_key(a) ==> old(self).mapped().at[a] != chunk,
            last_use <= over,
        ensures
            r is Err ==> final(self).mapped() == old(self).mapped(),
            r is Ok ==> final(self).mapped() == (MappedMemory {
                at: old(self).mapped().at.insert(at as int, chunk as int),
                ..old(self).mapped()
            }),
    ;

    /// Take away the chunk that stands at address `at`. **Nothing on the device touches it any
    /// more**: the last launch that did, `last_use`, a launch of kernels or a copy, is over with
    /// all before it.
    fn unmap(&mut self, at: u64, Ghost(last_use): Ghost<nat>, Ghost(over): Ghost<nat>) -> (r:
        Result<(), i32>)
        requires
            old(self).mapped().at.contains_key(at as int),
            last_use <= over,
        ensures
            r is Err ==> final(self).mapped() == old(self).mapped(),
            r is Ok ==> final(self).mapped() == (MappedMemory {
                at: old(self).mapped().at.remove(at as int),
                ..old(self).mapped()
            }),
    ;
}

/// The address of place `i`, counted from address `base`.
// verus-lint: allow(no-new-open-spec): a sum
pub open spec fn place_at(base: int, i: int, bytes: nat) -> int {
    base + i * bytes
}

/// **The size of a chunk**: `asked`, or what the driver advises. `unit` is the driver's smallest
/// one, and any positive multiple of it will do.
#[allow(clippy::manual_is_multiple_of, reason = "Verus specifies %, which the proofs read")]
pub fn chunk_size(unit: u64, advised: u64, asked: Option<u64>) -> (r: Result<u64, ChunkSizeRefused>)
    ensures
        r matches Ok(n) ==> n > 0 && unit > 0 && n as int % unit as int == 0 && n == (
        if asked is Some {
            asked->0
        } else {
            advised
        }),
        r is Err ==> unit == 0 || ({
            let n = if asked is Some {
                asked->0
            } else {
                advised
            };
            n == 0 || n as int % unit as int != 0
        }),
{
    let n = match asked {
        Some(n) => n,
        None => advised,
    };
    if unit == 0 {
        Err(ChunkSizeRefused::NoUnit)
    } else if n == 0 {
        Err(ChunkSizeRefused::Zero)
    } else if n % unit != 0 {
        Err(ChunkSizeRefused::NoMultiple { unit })
    } else {
        Ok(n)
    }
}

} // verus!
