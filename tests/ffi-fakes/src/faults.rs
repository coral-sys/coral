//! **Faults a test plants on one fake GPU, by the call's name** ([`fail`]): the vendor refuses that
//! call once, and nothing of it happens. (For a call that took effect and then reports an error see
//! [`crate::recorder::fail_next`].) The faults are the process's, as the fake's other records are.
use crate::test_support::current_device;
use std::collections::BTreeMap;
use std::ffi::c_int;
use std::sync::Mutex;

/// A vendor call that can be made to fail.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Call {
    /// A kernel launch outside a capture.
    Launch,
    /// A copy.
    Copy,
    /// The launch of a captured graph.
    GraphLaunch,
    /// A host wait for an event, or a query of one.
    EventWait,
    /// A host wait for a stream: what a drain makes.
    StreamWait,
    /// The instantiation of a captured graph, which makes it launchable.
    GraphMake,
    /// The read of a graph's edges: on ROCm before it is made and after, on CUDA after.
    GraphEdges,
    /// The destruction of a graph's executable.
    GraphDestroy,
    /// The start of a capture.
    Capture,
    /// A rank's join of a communicator.
    Join,
    /// A rank's end of its communicator, which RCCL calls an abort.
    CommEnd,
    /// The making of a chunk of mapped memory: the GPU is full.
    ChunkCreate,
    /// The mapping of a chunk.
    ChunkMap,
    /// The opening of a mapped chunk to its device.
    ChunkAccess,
    /// The unmapping of a chunk.
    ChunkUnmap,
}

/// What a call planted to fail returns (`hipErrorLaunchFailure`).
pub const FAILED: c_int = 719;

/// The faults planted and not met yet: how many good calls come before each.
static PLANTED: Mutex<BTreeMap<(c_int, Call), u32>> = Mutex::new(BTreeMap::new());

/// **Make one `call` on GPU `device` fail** with [`FAILED`]: the one after `after` more good ones.
pub fn fail(device: c_int, call: Call, after: u32) {
    if let Ok(mut p) = PLANTED.lock() {
        p.insert((device, call), after);
    }
}

/// The faults planted and not met yet. A test that planted one asks this, so that a fault that
/// never came is no pass.
pub fn left() -> Vec<(c_int, Call)> {
    PLANTED
        .lock()
        .map(|p| p.keys().copied().collect())
        .unwrap_or_default()
}

/// How many good ones still come before the fault planted on this call of this GPU: a test that
/// plants one far off counts the calls so.
pub fn still(device: c_int, call: Call) -> Option<u32> {
    PLANTED.lock().ok()?.get(&(device, call)).copied()
}

/// Takes back every fault not met yet.
pub fn clear() {
    if let Ok(mut p) = PLANTED.lock() {
        p.clear();
    }
}

/// Whether this `call`, made on the thread's current GPU, is planted to fail.
pub(crate) fn fails(call: Call) -> bool {
    let Ok(mut p) = PLANTED.lock() else {
        return false;
    };
    let at = (current_device(), call);
    match p.get_mut(&at) {
        Some(0) => p.remove(&at).is_some(),
        Some(after) => {
            *after -= 1;
            false
        }
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recorder::{instantiate, recording_syms};
    use crate::test_support::set_current_device;
    use coral_driver_ffi::{ChunkAccess, ChunkProperties, Handle, MemLocation};

    const ALL: [Call; 15] = [
        Call::Launch,
        Call::Copy,
        Call::GraphLaunch,
        Call::EventWait,
        Call::StreamWait,
        Call::GraphMake,
        Call::GraphEdges,
        Call::GraphDestroy,
        Call::Capture,
        Call::Join,
        Call::CommEnd,
        Call::ChunkCreate,
        Call::ChunkMap,
        Call::ChunkAccess,
        Call::ChunkUnmap,
    ];

    /// Makes `call` once on the thread's current GPU: what the vendor answers.
    fn make(call: Call) -> c_int {
        let s = recording_syms();
        let null = std::ptr::null_mut();
        let (mut stream, mut event, mut exec, mut comm): (Handle, Handle, Handle, Handle) =
            (null, null, null, null);
        let (id, mut bytes) = ([7u8; 128], [0u8; 2]);
        // SAFETY: every out-pointer is a live local, the copy is inside `bytes`, and the fake reads no argument of a kernel whose
        // sizes nobody registered.
        unsafe {
            assert_eq!(
                (
                    (s.stream_create_with_flags)(&mut stream, 0),
                    (s.event_create_with_flags)(&mut event, 0)
                ),
                (0, 0)
            );
            // Only the calls on a graph make one first: a planted `GraphMake` is for the call
            // itself.
            if matches!(call, Call::GraphLaunch | Call::GraphDestroy) {
                assert_eq!(
                    instantiate(&mut exec, null, &mut null.clone(), null.cast(), 0),
                    0
                );
            }
            match call {
                Call::Launch => {
                    (s.launch_kernel)(null, 1, 1, 1, 1, 1, 1, 0, stream, null.cast(), null.cast())
                }
                Call::Copy => (s.memcpy)(
                    bytes.as_mut_ptr().add(1).cast(),
                    bytes.as_ptr().cast(),
                    1,
                    0,
                    stream,
                ),
                Call::GraphLaunch => (s.graph_launch)(exec, stream),
                Call::EventWait => (s.event_synchronize)(event),
                Call::StreamWait => (s.stream_synchronize)(stream),
                Call::GraphMake => instantiate(&mut exec, null, &mut null.clone(), null.cast(), 0),
                Call::GraphEdges => {
                    let (mut graph, mut edges) = (null, 0);
                    assert_eq!((s.stream_begin_capture)(stream, 0), 0);
                    assert_eq!((s.stream_end_capture)(stream, &mut graph), 0);
                    crate::graph::get_edges(graph, null.cast(), null.cast(), &mut edges)
                }
                Call::GraphDestroy => (s.graph_exec_destroy)(exec),
                Call::Capture => (s.stream_begin_capture)(stream, 0),
                Call::Join => crate::rccl::comm_init_rank(&mut comm, 2, id.as_ptr(), 0),
                Call::CommEnd => {
                    assert_eq!(crate::rccl::comm_init_rank(&mut comm, 2, id.as_ptr(), 1), 0);
                    crate::rccl::comm_abort(comm)
                }
                Call::ChunkCreate | Call::ChunkMap | Call::ChunkAccess | Call::ChunkUnmap => {
                    chunk(call)
                }
            }
        }
    }

    /// One chunk of the thread's current GPU is made, mapped, opened and taken away, as far as
    /// `call`: its answer. The calls before it are good.
    fn chunk(call: Call) -> c_int {
        let m = crate::mapped::calls();
        const LEN: usize = 2 << 20;
        let location = MemLocation {
            kind: 1,
            id: current_device(),
        };
        let as_memory = ChunkProperties {
            kind: 1,
            shared_as: 0,
            location,
            unused: [0; 2],
        };
        let who = ChunkAccess { location, flags: 3 };
        let (mut handle, mut at) = (0, 0);
        // SAFETY: every out-pointer is a live local, and the fake refuses what it does not know.
        unsafe {
            let made = (m.create)(&mut handle, LEN, &as_memory, 0);
            if call == Call::ChunkCreate {
                return made;
            }
            assert_eq!((made, (m.reserve)(&mut at, LEN, 0, 0, 0)), (0, 0));
            let mapped = (m.map)(at, LEN, 0, handle, 0);
            if call == Call::ChunkMap {
                return mapped;
            }
            assert_eq!(mapped, 0);
            let opened = (m.set_access)(at, LEN, &who, 1);
            if call == Call::ChunkAccess {
                return opened;
            }
            assert_eq!(opened, 0);
            (m.unmap)(at, LEN)
        }
    }

    /// Each call fails once, on the GPU named and after as many good ones as asked for, and on no
    /// other GPU.
    #[test]
    fn a_planted_call_fails_once_on_its_gpu() {
        // GPUs that no other test of this process uses: the faults are the process's.
        let (gpu, other) = (71, 72);
        for call in ALL {
            fail(gpu, call, 1);
            set_current_device(other);
            assert_eq!(
                [make(call), make(call)],
                [0, 0],
                "{call:?} on the other GPU"
            );
            set_current_device(gpu);
            assert_eq!(
                [make(call), make(call), make(call)],
                [0, FAILED, 0],
                "{call:?}"
            );
            assert!(!left().contains(&(gpu, call)));
        }
        fail(gpu, Call::Copy, 0);
        assert!(left().contains(&(gpu, Call::Copy)));
        clear();
        assert_eq!(make(Call::Copy), 0);
    }
}
