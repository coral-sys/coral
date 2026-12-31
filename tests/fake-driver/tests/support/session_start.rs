//! **Sessions over the small model that start or do not** ([`Right`]): what opens is made once a
//! test file, and the fake GPU counts the waits, the buffers and the pinned slots that it is asked
//! for. The tests of a file take turns ([`turn`]).
#![allow(dead_code, reason = "each test file uses part of it")]
use coral_backend_hip::HipGpu;
use coral_backend_gpu::files::KernelFile;
use coral_fake_driver::stand_in::{StandIn, declare, copy_of};
use coral_backend_gpu_init::Pins;
use coral_fake_driver::startup::{open_on_fake, FakeSession};
use coral_fake_driver::{fake_device_edited, register_kernels, small};
use coral_driver_ffi::{CoreSyms, Handle};
use coral_ffi_fakes::recorder::{recording_syms, take_calls, Call};
use coral_plan_schema::open::{OpenConfig, SessionConfig};
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_runtime_serving::{NotStarted, MultiGpuLimits, TensorCodec, WordKindData};
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use std::ffi::{c_int, c_uint, c_void};
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};

/// What every wait for work on the fake GPU gives, and how many were asked for.
pub static WAITS: AtomicI32 = AtomicI32::new(0);
pub static ASKED: AtomicUsize = AtomicUsize::new(0);

extern "C" fn wait(_: *mut c_void) -> c_int {
    ASKED.fetch_add(1, Ordering::SeqCst);
    WAITS.load(Ordering::SeqCst)
}

/// The vendor's code for no memory (`hipErrorOutOfMemory`).
pub const NO_ROOM: c_int = 2;
/// The lengths of the buffers and of the pinned slots that the fake GPU was asked for since they
/// were last taken.
static BUFFERS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static SLOTS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
/// The fake GPU has no room for the buffer of this number in `BUFFERS`.
pub static FULL_AT: AtomicUsize = AtomicUsize::new(usize::MAX);

fn note(list: &Mutex<Vec<usize>>, len: usize) -> usize {
    let mut l = list.lock().unwrap_or_else(PoisonError::into_inner);
    l.push(len);
    l.len() - 1
}

pub fn taken(list: &Mutex<Vec<usize>>) -> Vec<usize> {
    std::mem::take(&mut *list.lock().unwrap_or_else(PoisonError::into_inner))
}

unsafe extern "C" fn malloc(p: *mut Handle, len: usize) -> c_int {
    if note(&BUFFERS, len) == FULL_AT.load(Ordering::SeqCst) {
        return NO_ROOM;
    }
    // SAFETY: the runtime's own out-pointer, handed on.
    unsafe { (recording_syms().malloc)(p, len) }
}

unsafe extern "C" fn host_alloc(p: *mut Handle, len: usize, flags: c_uint) -> c_int {
    note(&SLOTS, len);
    // SAFETY: as above.
    unsafe { (recording_syms().host_alloc)(p, len, flags) }
}

fn edit(s: &mut CoreSyms) {
    (s.stream_synchronize, s.event_synchronize, s.event_query) = (wait, wait, wait);
    (s.malloc, s.host_alloc) = (malloc, host_alloc);
}

fn device(ordinal: i32, kernels: &[KernelFile], matrix: &[PinnedFile]) -> Result<HipGpu, String> {
    register_kernels(kernels);
    fake_device_edited(ordinal, matrix, edit)
}

/// The fake GPU, its waits and what opens are the process's, so the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

pub fn turn() -> MutexGuard<'static, ()> {
    TURN.lock().unwrap_or_else(PoisonError::into_inner)
}

pub type Make = fn(i32, &[KernelFile], &[PinnedFile]) -> Result<HipGpu, String>;

/// What opens, made once: its weights are hashed. With one layer: these tests ask how a session
/// starts and how it ends, and none runs a step.
static RIGHT: LazyLock<Result<Right, String>> =
    LazyLock::new(|| Right::new(small::all_of_one_layer));

pub fn right() -> Result<&'static Right, String> {
    RIGHT.as_ref().map_err(Clone::clone)
}

/// The waits that a drop of the open session asks for. Asked for in a test's turn.
pub fn dropped() -> Result<usize, String> {
    static DROPPED: LazyLock<Result<usize, String>> = LazyLock::new(|| {
        ASKED.store(0, Ordering::SeqCst);
        drop(right()?.opened()?);
        Ok(ASKED.load(Ordering::SeqCst))
    });
    DROPPED.clone()
}

/// The lengths of the buffers and of the pinned slots that a start asks for.
type Lengths = (Vec<usize>, Vec<usize>);

/// The buffers and the slots of a session that starts. Asked for in a test's turn.
pub fn whole() -> Result<Lengths, String> {
    static WHOLE: LazyLock<Result<Lengths, String>> = LazyLock::new(|| {
        let right = right()?;
        let Asked {
            buffers,
            slots,
            refused,
        } = asked_at_start(right, right.session.clone())?;
        refused.map_or(Ok((buffers, slots)), |n| {
            Err(format!("it does not start: {:?}", n.why))
        })
    });
    WHOLE.clone()
}

/// What opens, the pins of its files, and a session that its plans take.
pub struct Right {
    pub open: OpenConfig,
    pub by: Pins,
    pub session: SessionConfig,
}

impl Right {
    /// That of the small model that `of` makes.
    pub fn new(of: fn(&StandIn) -> Result<small::SmallModel, String>) -> Result<Self, String> {
        let made = small::files()?;
        let small::SmallModel {
            mut open, session, ..
        } = of(&made)?;
        declare(&mut open)?;
        let by = made.pins();
        Ok(Right { open, by, session })
    }

    pub fn opened(&self) -> Result<FakeSession<Make>, String> {
        open_on_fake(self.open.clone(), copy_of(&self.by), device as Make)
            .map_err(|why| format!("{why:?}"))
    }

    /// Why no session starts as `c` says, over a GPU that is open.
    pub fn refused(&self, c: SessionConfig) -> Result<NotStarted, String> {
        let cache = RadixConfig::try_new(16, 4).ok();
        started(self.opened()?, c, cache).ok_or_else(|| "it started".to_string())
    }
}

pub fn started(
    s: FakeSession<Make>,
    c: SessionConfig,
    cache: Option<RadixConfig>,
) -> Option<NotStarted> {
    s.running::<RadixCache>(
        c,
        TensorCodec::Int(WordKindData::U32),
        cache,
        MultiGpuLimits {
            depth: 1,
            feed: false,
        },
    )
    .err()
}

/// What the vendor was asked for while a session started, by length, and why it did not start.
pub struct Asked {
    pub buffers: Vec<usize>,
    pub slots: Vec<usize>,
    pub refused: Option<NotStarted>,
}

/// **What the vendor was called for while a session started**, in order, up to the start's end:
/// over a GPU that keeps the recorder's own calls.
pub fn calls_of_a_start(right: &Right) -> Result<Vec<Call>, String> {
    fn recorded(
        ordinal: i32,
        kernels: &[KernelFile],
        matrix: &[PinnedFile],
    ) -> Result<HipGpu, String> {
        register_kernels(kernels);
        fake_device_edited(ordinal, matrix, |_| {})
    }
    let s = open_on_fake(right.open.clone(), copy_of(&right.by), recorded as Make)
        .map_err(|why| format!("{why:?}"))?;
    drop(take_calls());
    let policy = RadixConfig::try_new(16, 4).ok();
    let rule = MultiGpuLimits {
        depth: 1,
        feed: false,
    };
    let running = s.running::<RadixCache>(
        right.session.clone(),
        TensorCodec::Int(WordKindData::U32),
        policy,
        rule,
    );
    let calls = take_calls();
    running
        .map(|_session| calls)
        .map_err(|n| format!("it does not start: {:?}", n.why))
}

/// The session of `c` starts over a GPU that is open.
pub fn asked_at_start(right: &Right, c: SessionConfig) -> Result<Asked, String> {
    let s = right.opened()?;
    drop((taken(&BUFFERS), taken(&SLOTS)));
    let refused = started(s, c, RadixConfig::try_new(16, 4).ok());
    Ok(Asked {
        buffers: taken(&BUFFERS),
        slots: taken(&SLOTS),
        refused,
    })
}
