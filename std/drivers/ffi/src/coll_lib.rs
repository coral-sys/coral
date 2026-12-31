//! **An open collective library, the same for both vendors** ([`CollLibrary`]): its entry points, a
//! join, a call, a communicator, and the reviewed tuner beside it ([`CollSet`]). NCCL and RCCL have
//! one C interface (`nccl.h`, `rccl.h`).
//!
//! What differs between them stands in a constant of each ([`CollVendor`]) and in each vendor's own
//! open, which has its own steps in its own order. What a call may touch is asked in
//! [`crate::checks::coll`], and which calls are made of it in [`crate::coll`].
use std::any::Any;
use std::ffi::c_int;
use std::mem::ManuallyDrop;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use crate::coll::{
    AllGather, AllReduce, Broadcast, CollEntries, GroupFn, RecvFn, ReduceScatter, SendFn,
};
use crate::gpu::{CollCall, CollOp, CollOpened, RankOf, GROUP_ID_BYTES};
use crate::{
    AbortFlag, CollEnv, CommAbortFn, CommAbortHandle, CommCell, DeviceBind, DriverRuntime, FfiErr,
    Handle, LoadLatch, PinnedLibrary, PinnedTuner, ReviewedTuner, VendorError, LATER_LOADS,
};

/// `ncclUniqueId`: 128 bytes (NCCL 2.27.7's and RCCL 2.27.7's headers), which a join takes by
/// value.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct UniqueId {
    /// Its bytes.
    pub internal: [u8; GROUP_ID_BYTES],
}

/// `ncclGetUniqueId(uniqueId)`.
pub type GetUniqueId = unsafe extern "C" fn(*mut UniqueId) -> c_int;
/// `ncclCommInitRank(comm, nranks, commId, rank)`: the id by value.
pub type CommInitRank = unsafe extern "C" fn(*mut Handle, c_int, UniqueId, c_int) -> c_int;
/// Whether the library made the calling thread's last all-reduce (1), or a plug-in in its place
/// (0).
pub type ByLibrary = unsafe extern "C" fn() -> c_int;

/// **The functions that are called**: the library's own, or a plug-in's in the place of some
/// ([`CollLibrary::give_way`]).
#[derive(Clone, Copy)]
pub struct CollSymbols {
    /// `ncclGetUniqueId`.
    pub get_unique_id: GetUniqueId,
    /// `ncclCommInitRank`.
    pub comm_init_rank: CommInitRank,
    /// `ncclCommAbort`.
    pub comm_abort: CommAbortFn,
    /// Those that enqueue.
    pub calls: CollEntries,
    /// Who made the last sum, where a plug-in makes some of them and says so. `None`: every sum
    /// counts as the library's.
    pub by_library: Option<ByLibrary>,
}

impl CollSymbols {
    /// Those of `lib`, each by its name in `nccl.h` and `rccl.h`. A missing one fails the load by
    /// that name. `ncclCommAbort` is among them and `ncclCommDestroy` is not: a destroy waits for a
    /// peer that may have died.
    fn of(lib: &PinnedLibrary) -> Result<CollSymbols, FfiErr> {
        // SAFETY: each has the C type of the function of its name.
        unsafe {
            Ok(CollSymbols {
                get_unique_id: lib.get::<GetUniqueId>("ncclGetUniqueId")?,
                comm_init_rank: lib.get::<CommInitRank>("ncclCommInitRank")?,
                comm_abort: lib.get::<CommAbortFn>("ncclCommAbort")?,
                calls: CollEntries {
                    all_reduce: lib.get::<AllReduce>("ncclAllReduce")?,
                    all_gather: lib.get::<AllGather>("ncclAllGather")?,
                    broadcast: lib.get::<Broadcast>("ncclBroadcast")?,
                    reduce_scatter: lib.get::<ReduceScatter>("ncclReduceScatter")?,
                    send: lib.get::<SendFn>("ncclSend")?,
                    recv: lib.get::<RecvFn>("ncclRecv")?,
                    group_start: lib.get::<GroupFn>("ncclGroupStart")?,
                    group_end: lib.get::<GroupFn>("ncclGroupEnd")?,
                },
                by_library: None,
            })
        }
    }
}

/// **What is a vendor's own in its collective library.**
pub struct CollVendor {
    /// The library's name, for messages.
    pub name: &'static str,
    /// The file names of the library and of its tuner plug-in, in load order.
    pub files: [&'static str; 2],
    /// The library's codes of the element types that a call may have.
    pub types: [c_int; 3],
    /// The variable that names the tuner plug-in's file.
    pub tuner: &'static str,
    /// **Whether what the process has loaded is still what was pinned**, and whatever else that
    /// vendor asks after its library ran. The list that the library was opened under is asked
    /// beside it.
    pub look: fn() -> Result<(), FfiErr>,
}

/// What keeps a library loaded.
pub type KeepsLoaded = Arc<dyn Any + Send + Sync>;

/// **An open collective library.**
pub struct CollLibrary {
    vendor: &'static CollVendor,
    symbols: CollSymbols,
    digest: [u8; 32],
    /// The environment that it was opened under, checked again with every look.
    env: CollEnv,
    /// The process's later-load latch ([`LATER_LOADS`]): a look that failed poisons it, and it then
    /// refuses every communicator.
    latch: &'static LoadLatch,
    /// The library, with the plug-in whose functions are called in the place of its own. Each
    /// communicator's cell holds a clone, so both close after every communicator, abort handle and
    /// entry point.
    keep: KeepsLoaded,
}

// SAFETY: a library's entry points may be called from any host thread. A communicator's handle is used only under its cell's lock (`CommCell`), so by one thread at
// a time, which the libraries' contracts allow.
unsafe impl Send for CollLibrary {}
// SAFETY: as above, from any host thread at once: each call names its own communicator, under its cell's lock, and its own stream. NVIDIA excludes calls from two threads for
// communicators on one GPU; this type does not keep a caller from them (assumption `std/drivers/cuda` says who does). Its other fields are entry points, the digest, the environment (read only
// after the open), the latch (an atomic) and a reference count. Every rank of a one-process group holds the one loaded library.
unsafe impl Sync for CollLibrary {}

impl CollLibrary {
    /// **The library `lib` of `vendor`**, opened under the environment `env`.
    pub fn open(
        vendor: &'static CollVendor,
        lib: PinnedLibrary,
        env: CollEnv,
    ) -> Result<Self, FfiErr> {
        let (symbols, digest) = (CollSymbols::of(&lib)?, lib.digest());
        // SAFETY: the symbols are `lib`'s own, and it keeps them.
        Ok(unsafe { CollLibrary::of(vendor, symbols, digest, env, Arc::new(lib)) })
    }

    /// The library whose functions are `symbols`.
    ///
    /// # Safety
    /// Each function has the C type of its field and does what the header says of it, for as long
    /// as `keep` lives.
    pub unsafe fn of(
        vendor: &'static CollVendor,
        symbols: CollSymbols,
        digest: [u8; 32],
        env: CollEnv,
        keep: KeepsLoaded,
    ) -> Self {
        CollLibrary {
            vendor,
            symbols,
            digest,
            env,
            latch: &LATER_LOADS,
            keep,
        }
    }

    /// The functions that are called.
    pub fn symbols(&self) -> CollSymbols {
        self.symbols
    }

    /// **Lets the functions `symbols` be called from now on**, some of them the plug-in's that
    /// `plug_in` keeps loaded. The plug-in stays loaded for as long as the library does, since
    /// every communicator made from here on ends by its abort.
    ///
    /// # Safety
    /// As for [`CollLibrary::of`], for as long as the library and `plug_in` live; the abort ends
    /// what the join makes.
    pub unsafe fn give_way(&mut self, symbols: CollSymbols, plug_in: KeepsLoaded) {
        self.keep = Arc::new((Arc::clone(&self.keep), plug_in));
        self.symbols = symbols;
    }

    /// The SHA-256 of its file.
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// **The look at what is loaded**: the process still runs under the library's list, and what
    /// the vendor asks ([`CollVendor::look`]).
    fn look(&self) -> Result<(), VendorError> {
        let same = self.env.check_process();
        same.and_then(|()| (self.vendor.look)()).map_err(|e| {
            let name = self.vendor.name;
            crate::report(format_args!(
                "coral-ffi-common: {name}'s look after its load: {e}"
            ));
            VendorError::NOT_SUPPORTED
        })
    }

    /// A new group's id: rank 0 makes it, the other ranks receive it.
    pub fn unique_id(&self) -> Result<[u8; GROUP_ID_BYTES], VendorError> {
        self.latch.live()?;
        let mut id = UniqueId {
            internal: [0; GROUP_ID_BYTES],
        };
        // SAFETY: one writable id.
        VendorError::check(unsafe { (self.symbols.get_unique_id)(&mut id) })?;
        Ok(id.internal)
    }

    /// **Joins the group `id` as rank `at.rank` of `at.nranks`**, on the device that `on` makes
    /// current. It blocks until every rank has joined, so it borrows no runtime and can run on a
    /// thread of its own. The caller that waited for it turns the result into a communicator
    /// ([`UncheckedComm::checked`]).
    pub fn join(
        &self,
        on: DeviceBind,
        id: &[u8; GROUP_ID_BYTES],
        at: RankOf,
    ) -> Result<UncheckedComm, VendorError> {
        let refused = |_| VendorError::INVALID_VALUE;
        let (rank, nranks) = (
            c_int::try_from(at.rank).map_err(refused)?,
            c_int::try_from(at.nranks).map_err(refused)?,
        );
        if rank >= nranks {
            return Err(VendorError::INVALID_VALUE);
        }
        self.latch.live()?;
        on.bind()?;
        let mut handle: Handle = std::ptr::null_mut();
        // SAFETY: one-pointer output; the id is 128 bytes by value; `0 <= rank < nranks`.
        VendorError::check(unsafe {
            (self.symbols.comm_init_rank)(&mut handle, nranks, UniqueId { internal: *id }, rank)
        })?;
        let (abort, group, keep) = (
            self.symbols.comm_abort,
            AbortFlag::of_group(id),
            Arc::clone(&self.keep),
        );
        // SAFETY: a communicator that the join just made on `on`'s device, owned by nothing else; `abort` ends what that join makes, and `keep` holds the library or
        // libraries that both are of.
        let cell =
            unsafe { CommCell::new(handle, abort, on, self.vendor.name, self.latch, group, keep) };
        Ok(UncheckedComm(ManuallyDrop::new(CollComm {
            cell,
            at,
            scanned: AtomicBool::new(false),
        })))
    }

    /// **Enqueues collective `a`** on `comm` and `stream`; with `record`, into the open capture.
    /// What it may touch is asked before ([`CollEntries::enqueue`]).
    ///
    /// The first call of a communicator that ran the library is followed by the look at what is
    /// loaded, for a library may load more in it. A sum that a plug-in made ran no library: no look
    /// follows, and it stands for none, so the next call of the library makes it. A failed call
    /// comes back as it is.
    pub fn run_coll(
        &self,
        comm: &CollComm,
        record: bool,
        a: &CollCall,
        stream: &DriverRuntime,
    ) -> Result<(), VendorError> {
        // SAFETY: the calls and `comm`'s abort are of the same library or plug-in, and `comm`'s cell holds both; `comm` was joined through them as rank `comm.at`.
        let r = unsafe {
            self.symbols
                .calls
                .enqueue(&comm.cell, comm.at, record, a, stream)
        };
        let latch = comm.cell.latch();
        // SAFETY: a function of the plug-in that takes nothing and reads a number of the calling thread, which made the call.
        let ours = || self.symbols.by_library.is_some_and(|f| unsafe { f() } == 0);
        if a.op == CollOp::AllReduceSum && r.is_ok() && ours() {
            return latch.live();
        }
        latch.after_call(&comm.scanned, r, || self.look())
    }
}

/// **What a join gave, before the look that follows it.** If it is dropped, the communicator is
/// leaked and never aborted: a join may end long after its rank stopped waiting, when the other
/// ranks' devices are gone. Only a caller that still waits turns it into a communicator.
pub struct UncheckedComm(ManuallyDrop<CollComm>);

impl UncheckedComm {
    /// The communicator, once the look of `lib`, which gave it, passes. If it fails, the
    /// communicator is aborted.
    pub fn checked(self, lib: &CollLibrary) -> Result<CollComm, VendorError> {
        let comm = ManuallyDrop::into_inner(self.0);
        lib.latch.check(|| lib.look())?;
        Ok(comm)
    }
}

/// **One rank's communicator**: its handle in a [`CommCell`], shared with its abort handles, and
/// its place in the group. On drop it is aborted (`ncclCommAbort`, with its device current) and
/// never destroyed, so a teardown after a peer died in the middle of a collective returns. Once an
/// abort was asked for, a call is refused before the library. The cell keeps the library loaded.
pub struct CollComm {
    /// The handle and the device it was made on. Every call on it refuses a stream of another
    /// device.
    cell: Arc<CommCell>,
    at: RankOf,
    /// Whether the look passed after this communicator's first successful call of the library. It
    /// is per communicator, so per rank: a library may load more in each rank's first call, so each
    /// is followed by its own look and never skipped because another rank's ran first.
    scanned: AtomicBool,
}

impl CollComm {
    /// This rank's index and the group's size.
    pub fn rank(&self) -> RankOf {
        self.at
    }
    /// The group's abort flag.
    pub fn abort_flag(&self) -> AbortFlag {
        self.cell.group().clone()
    }
    /// A handle by which another thread can abort it.
    pub fn abort_handle(&self) -> CommAbortHandle {
        CommAbortHandle::of(&self.cell)
    }
}

impl Drop for CollComm {
    fn drop(&mut self) {
        // A failed abort is written down by the cell, and nothing more can be done here.
        let _logged = self.cell.abort().is_ok();
    }
}

/// **The process's collective library with its reviewed tuner**: what a backend holds.
pub struct CollSet {
    lib: CollLibrary,
    tuner: [u8; 32],
    live: Box<dyn Fn() -> Result<Option<u64>, FfiErr> + Send + Sync>,
}

impl CollSet {
    /// **`lib` with the tuner `tuner`**, whose path the library's list must name. `sums` then lets
    /// the plug-in's own functions be called, where its file has some.
    pub fn of<T: ReviewedTuner + Send + Sync + 'static>(
        mut lib: CollLibrary,
        tuner: Arc<PinnedTuner<T>>,
        sums: impl FnOnce(&mut CollLibrary, &Arc<PinnedTuner<T>>) -> Result<(), FfiErr>,
    ) -> Result<CollSet, FfiErr> {
        lib.env.check_tuner_path(lib.vendor.tuner, tuner.path())?;
        sums(&mut lib, &tuner)?;
        let digest = tuner.digest();
        let live = Box::new(move || tuner.live_communicators().map(Some));
        Ok(CollSet {
            lib,
            tuner: digest,
            live,
        })
    }

    /// A set over pretend entry points, with a tuner that says it has the digest `tuner` and counts
    /// `live`: only in a build with the pretend driver.
    #[cfg(coral_fake_driver)]
    pub fn pretended(lib: CollLibrary, tuner: [u8; 32], live: Option<u64>) -> CollSet {
        CollSet {
            lib,
            tuner,
            live: Box::new(move || Ok(live)),
        }
    }

    /// The library.
    pub fn library(&self) -> &CollLibrary {
        &self.lib
    }

    /// The environment that it was opened under, its element types and its files.
    pub fn opened(&self) -> CollOpened {
        let CollVendor {
            files: [lib, plug_in],
            types,
            tuner,
            ..
        } = *self.lib.vendor;
        CollOpened {
            env: self.lib.env.said(tuner, &self.tuner),
            types: types.to_vec(),
            files: [(lib, self.lib.digest), (plug_in, self.tuner)],
        }
    }

    /// How many communicators the tuner counts. Only a pretend library answers `None`: the caller
    /// then counts by itself, so nothing is checked.
    pub fn tuner_live(&self) -> Result<Option<u64>, FfiErr> {
        (self.live)()
    }
}

#[cfg(test)]
mod tests;
