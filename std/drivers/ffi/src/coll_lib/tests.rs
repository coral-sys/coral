//! A join, the look that follows it, a call and an end, over functions that only count. No library
//! is opened: a communicator's handle is a number.
use super::*;
use crate::tests::fake;
use crate::tests::pinned_lib::{plugin_so, Named};
use crate::DeviceBuffer;
use std::ffi::c_void;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering::SeqCst};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// The counters are the process's, so the tests take turns.
static TURN: Mutex<()> = Mutex::new(());
static JOINS: AtomicU32 = AtomicU32::new(0);
static ABORTS: AtomicU32 = AtomicU32::new(0);
static LOOKS: AtomicU32 = AtomicU32::new(0);
/// The number of the last group asked for.
static GROUP: AtomicU32 = AtomicU32::new(0);
/// Whether the next looks pass.
static PASSES: AtomicBool = AtomicBool::new(true);
/// What `by_library` answers: 0 when the last sum was our own.
static BY_LIBRARY: AtomicI32 = AtomicI32::new(1);
/// What every call that enqueues answers.
static ANSWER: AtomicI32 = AtomicI32::new(0);

/// The id of that group.
fn asked() -> [u8; 128] {
    [GROUP.load(SeqCst).to_le_bytes()[0]; 128]
}

unsafe extern "C" fn id(id: *mut UniqueId) -> c_int {
    unsafe { *id = UniqueId { internal: [9; 128] } };
    0
}
unsafe extern "C" fn join(comm: *mut Handle, nranks: c_int, id: UniqueId, rank: c_int) -> c_int {
    assert!(
        (nranks, id.internal, rank) == (2, asked(), 1),
        "as the caller said"
    );
    JOINS.fetch_add(1, SeqCst);
    unsafe { *comm = std::ptr::without_provenance_mut(8) };
    0
}
unsafe extern "C" fn abort(_: Handle) -> c_int {
    ABORTS.fetch_add(1, SeqCst);
    0
}
/// The latch that the next sum poisons while it runs, as another rank's look on a thread of its own
/// may.
static SPOILS: Mutex<Option<&'static LoadLatch>> = Mutex::new(None);

unsafe extern "C" fn reduce(
    _: *const c_void,
    _: Handle,
    _: usize,
    _: c_int,
    _: c_int,
    _: Handle,
    _: Handle,
) -> c_int {
    let spoils = SPOILS.lock().unwrap_or_else(PoisonError::into_inner).take();
    if let Some(latch) = spoils {
        assert!(latch.check(|| Err(VendorError::NOT_SUPPORTED)).is_err());
    }
    ANSWER.load(SeqCst)
}
unsafe extern "C" fn gather(
    _: *const c_void,
    _: Handle,
    _: usize,
    _: c_int,
    _: Handle,
    _: Handle,
) -> c_int {
    ANSWER.load(SeqCst)
}
unsafe extern "C" fn send(
    _: *const c_void,
    _: usize,
    _: c_int,
    _: c_int,
    _: Handle,
    _: Handle,
) -> c_int {
    ANSWER.load(SeqCst)
}
unsafe extern "C" fn recv(_: Handle, _: usize, _: c_int, _: c_int, _: Handle, _: Handle) -> c_int {
    ANSWER.load(SeqCst)
}
unsafe extern "C" fn group() -> c_int {
    0
}
unsafe extern "C" fn by_library() -> c_int {
    BY_LIBRARY.load(SeqCst)
}
static COUNTED: CollVendor = CollVendor {
    name: "a counted library",
    files: ["lib", "plug-in"],
    types: [2, 7, 9],
    tuner: "CORAL_NO_SUCH_TUNER",
    look: || {
        LOOKS.fetch_add(1, SeqCst);
        let refused = || FfiErr::ClosureOutside("something else is loaded".into());
        PASSES.load(SeqCst).then_some(()).ok_or_else(refused)
    },
};

struct Setting {
    lib: CollLibrary,
    rt: DriverRuntime,
    _memory: DeviceBuffer,
    _turn: MutexGuard<'static, ()>,
}

/// The library with a latch of its own, a runtime on a GPU of its own, and 4,096 bytes of its
/// memory at 0x1000.
fn setting() -> Setting {
    let turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    for n in [&JOINS, &ABORTS, &LOOKS] {
        n.store(0, SeqCst);
    }
    PASSES.store(true, SeqCst);
    BY_LIBRARY.store(1, SeqCst);
    ANSWER.store(0, SeqCst);
    let symbols = CollSymbols {
        get_unique_id: id,
        comm_init_rank: join,
        comm_abort: abort,
        calls: CollEntries {
            all_reduce: reduce,
            all_gather: gather,
            broadcast: reduce,
            reduce_scatter: reduce,
            send,
            recv,
            group_start: group,
            group_end: group,
        },
        by_library: Some(by_library),
    };
    let scope = crate::CollEnvScope {
        prefixes: &["CORAL_NO_SUCH_"],
        runtime: &[],
    };
    let env = CollEnv::new(scope, &[]).unwrap();
    // SAFETY: the functions above have these types, and nothing has to be kept loaded.
    let lib = unsafe { CollLibrary::of(&COUNTED, symbols, [3; 32], env, Arc::new(())) };
    let lib = CollLibrary {
        latch: Box::leak(Box::default()),
        ..lib
    };
    let rt = unsafe { DriverRuntime::new(fake(), vec![], 0) }.unwrap();
    let memory =
        unsafe { DeviceBuffer::from_raw(&rt, std::ptr::without_provenance_mut(0x1000), 4096) };
    Setting {
        lib,
        rt,
        _memory: memory,
        _turn: turn,
    }
}

impl Setting {
    /// A join to a group of its own: one that was aborted refuses every call for good.
    fn joined(&self) -> UncheckedComm {
        GROUP.fetch_add(1, SeqCst);
        self.lib
            .join(
                self.rt.device_bind(),
                &asked(),
                RankOf { rank: 1, nranks: 2 },
            )
            .unwrap()
    }
    fn run(&self, comm: &CollComm, op: CollOp) -> Option<u32> {
        let a = CollCall {
            op,
            send: 0x1000,
            recv: 0x1800,
            count: 16,
            dtype: 9,
        };
        self.lib
            .run_coll(comm, false, &a, &self.rt)
            .err()
            .map(|e| e.code())
    }
}

/// How often the library joined, aborted and looked.
fn counts() -> (u32, u32, u32) {
    (JOINS.load(SeqCst), ABORTS.load(SeqCst), LOOKS.load(SeqCst))
}

/// **What a join gave becomes a communicator only past the look.** One that passes gives a live
/// communicator, which its owner's drop ends. A result that nobody takes is leaked, not aborted. A
/// look that fails aborts the communicator and poisons the latch: from then on an id, a join and
/// what an earlier join gave are refused, and the library is not asked.
#[test]
fn a_join_gives_a_communicator_only_past_the_look() {
    let s = setting();
    let comm = s.joined().checked(&s.lib).unwrap();
    assert_eq!(
        (comm.rank(), counts()),
        (RankOf { rank: 1, nranks: 2 }, (1, 0, 1))
    );
    let watch = comm.abort_handle();
    drop(comm);
    assert_eq!(
        counts(),
        (1, 1, 1),
        "its owner's drop ends it, whoever else holds a handle"
    );
    drop(watch);
    {
        let _left = s.joined();
    }
    assert_eq!(counts(), (2, 1, 1), "a join that nobody takes is leaked");
    let (first, second) = (s.joined(), s.joined());
    PASSES.store(false, SeqCst);
    let refused = Some(VendorError::NOT_SUPPORTED);
    assert_eq!(first.checked(&s.lib).err(), refused);
    assert_eq!(counts(), (4, 2, 2), "the refused communicator is aborted");
    PASSES.store(true, SeqCst);
    assert_eq!(second.checked(&s.lib).err(), refused);
    assert_eq!(counts(), (4, 3, 2), "refused by the latch, with no look");
    let late = s
        .lib
        .join(s.rt.device_bind(), &[9; 128], RankOf { rank: 1, nranks: 2 });
    assert_eq!((late.err(), s.lib.unique_id().err()), (refused, refused));
    assert_eq!(counts(), (4, 3, 2), "the library is not asked");
}

/// **A rank outside its group is refused before the library**, and so is a group that no `int`
/// counts. Control: the rank inside.
#[test]
fn a_rank_outside_its_group_joins_nothing() {
    let s = setting();
    let many = 1 << 31;
    for (rank, nranks) in [(2, 2), (0, 0), (1, many), (many, many + 1)] {
        let r = s
            .lib
            .join(s.rt.device_bind(), &[9; 128], RankOf { rank, nranks });
        assert_eq!(
            r.err(),
            Some(VendorError::INVALID_VALUE),
            "{rank} of {nranks}"
        );
    }
    assert_eq!(counts(), (0, 0, 0));
    {
        let _left = s.joined();
    }
    assert_eq!(counts(), (1, 0, 0));
}

/// **When a call is followed by the look**: the first of a communicator that ran the library is,
/// and no later one. A sum of our own ran no library: no look follows it, and it stands for none,
/// so the next call of the library makes it. A failed call comes back with its own error, without a
/// look. A look that failed refuses that call and every later one, a sum of our own too.
#[test]
fn only_a_sum_of_our_own_goes_without_the_look() {
    let s = setting();
    let (sum, other) = (CollOp::AllReduceSum, CollOp::AllGather);
    let (ours, librarys) = (0, 1);
    // Each call as the operation, who made the last sum, and what the library answers; then its
    // error and how many looks it made.
    let calls = |passes: bool, list: &[(CollOp, c_int, c_int)]| {
        PASSES.store(true, SeqCst);
        let comm = s.joined().checked(&s.lib).unwrap();
        PASSES.store(passes, SeqCst);
        let one = |&(op, by, answer): &(CollOp, c_int, c_int)| {
            BY_LIBRARY.store(by, SeqCst);
            ANSWER.store(answer, SeqCst);
            let before = LOOKS.load(SeqCst);
            (s.run(&comm, op), LOOKS.load(SeqCst) - before)
        };
        list.iter().map(one).collect::<Vec<_>>()
    };
    let (looks, none) = ((None, 1), (None, 0));
    assert_eq!(
        calls(
            true,
            &[(sum, librarys, 0), (sum, librarys, 0), (other, ours, 0)]
        ),
        [looks, none, none]
    );
    assert_eq!(
        calls(
            true,
            &[
                (sum, ours, 0),
                (sum, ours, 0),
                (other, ours, 0),
                (other, ours, 0)
            ]
        ),
        [none, none, looks, none]
    );
    assert_eq!(
        calls(true, &[(sum, ours, 5), (other, ours, 5), (other, ours, 0)]),
        [(Some(5), 0), (Some(5), 0), looks]
    );
    let refused = Some(VendorError::NOT_SUPPORTED.code());
    assert_eq!(
        calls(
            false,
            &[
                (sum, ours, 0),
                (other, ours, 0),
                (sum, ours, 0),
                (other, ours, 0)
            ]
        ),
        [none, (refused, 1), (refused, 0), (refused, 0)]
    );
}

/// **A sum of our own is refused if the latch is poisoned while it runs**, though it makes no look
/// itself.
#[test]
fn a_look_that_fails_during_a_sum_of_our_own_refuses_it() {
    let s = setting();
    let comm = s.joined().checked(&s.lib).unwrap();
    BY_LIBRARY.store(0, SeqCst);
    assert_eq!(s.run(&comm, CollOp::AllReduceSum), None, "control");
    *SPOILS.lock().unwrap() = Some(s.lib.latch);
    let refused = Some(VendorError::NOT_SUPPORTED.code());
    assert_eq!(s.run(&comm, CollOp::AllReduceSum), refused);
}

/// **The set holds the tuner that the library's list names**: with it the plug-in's functions are
/// asked for once, and the set says the tuner's digest and count. A tuner at another path, or with
/// none on the list, is refused before that.
#[test]
fn a_set_holds_the_tuner_that_its_list_names() {
    let work = std::env::temp_dir().join(format!("coral-set-test-{}", std::process::id()));
    std::fs::create_dir_all(&work).unwrap();
    let code = plugin_so(
        &work,
        "libset.so",
        "unsigned long coral_tuner_live(void) { return 5; }\n",
    );
    std::fs::remove_dir_all(&work).unwrap();
    let own = coral_tcb::digest::sha256(&code);
    let tuner = PinnedTuner::<Named>::load(&code, &own, |b| {
        PinnedLibrary::open_with_env(b, &crate::LoaderEnv::default())
    });
    let tuner = Arc::new(tuner.unwrap());
    let scope = crate::CollEnvScope {
        prefixes: &["CORAL_NO_SUCH_"],
        runtime: &[],
    };
    let set = |list: &[(&str, &str)]| {
        let (mut lib, mut asked) = (setting().lib, 0);
        lib.env = CollEnv::new(scope, list).unwrap();
        let set = CollSet::of(lib, Arc::clone(&tuner), |_, _| {
            asked += 1;
            Ok(())
        });
        (set, asked)
    };
    for list in [&[][..], &[(COUNTED.tuner, "/proc/self/fd/0")]] {
        let (set, asked) = set(list);
        assert!(matches!(&set.err(), Some(FfiErr::EnvRefused(_))) && asked == 0);
    }
    let (set, asked) = set(&[(COUNTED.tuner, tuner.path())]);
    let set = set.unwrap();
    assert_eq!((asked, set.tuner_live().unwrap()), (1, Some(5)));
    let said = set.opened();
    assert_eq!(said.files, [("lib", [3; 32]), ("plug-in", own)]);
    let hex: String = own.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(said.env, [(COUNTED.tuner.to_string(), hex)]);
    assert_eq!(said.types, COUNTED.types);
}

/// **A communicator keeps the library and the plug-in whose abort it calls**: both stay when the
/// library's owner is gone, and go with the communicator.
#[test]
fn a_communicator_keeps_the_library_and_its_plug_in() {
    let mut s = setting();
    let (library, plug_in): (KeepsLoaded, KeepsLoaded) =
        (Arc::new("a library"), Arc::new("its plug-in"));
    let both = [Arc::downgrade(&library), Arc::downgrade(&plug_in)];
    let there = || both.each_ref().map(|w| w.strong_count() > 0);
    s.lib.keep = library;
    let symbols = s.lib.symbols();
    // SAFETY: the functions stay as they are.
    unsafe { s.lib.give_way(symbols, plug_in) };
    let comm = s.joined().checked(&s.lib).unwrap();
    s.lib.keep = Arc::new(());
    assert_eq!(there(), [true, true], "the communicator holds both");
    drop(comm);
    assert_eq!(there(), [false, false], "and nobody else does");
}
