//! **The one BLASLt handle of both vendors** (`coral_driver_ffi::blaslt::LtHandle`), over a pretend
//! library that behaves as both do: a handle belongs to the GPU that was current when it was made,
//! and a call on it with another GPU current is refused by the library. What each vendor's own
//! library is asked and handed is tested beside its binding.
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]

use std::cell::{Cell, RefCell};
use std::ffi::{c_int, c_void};
use std::sync::Arc;

use coral_driver_ffi::blaslt::{LtEntries, LtHandle, LtLibrary, LtPick, LtQuestion};
use coral_driver_ffi::{
    CoreSyms, DeviceBuffer, DriverRuntime, FfiErr, GpuClaimRefusal, LibBatch, LibMatmul, LibRun,
    LibShape, LtRowAxis, LtTemplate, LtTemplateMat, VendorError,
};
use coral_ffi_fakes::stub_library::no_child_starts;
use coral_ffi_fakes::test_support::{
    another_gpu, current_device, fail_set_device, fake_syms, set_current_device,
};

type P = *mut c_void;
type C = *const c_void;

/// What the library answers for another GPU's handle.
const FOREIGN: c_int = 400;
const WRONG: VendorError = VendorError::INVALID_VALUE;

/// What the library was asked, or ran: the scalars, the columns of the four layouts, the algorithm.
type Asked = ((f32, f32), [usize; 4], [u64; 8]);
/// The same of a product, and its operands, its workspace and the workspace's length.
type Ran = (Asked, [usize; 4], (usize, usize));

thread_local! {
    static ASKED: RefCell<Vec<Asked>> = const { RefCell::new(Vec::new()) };
    static RAN: RefCell<Vec<Ran>> = const { RefCell::new(Vec::new()) };
    /// What was ended, with the GPU that was current.
    static ENDED: RefCell<Vec<(&'static str, c_int)>> = const { RefCell::new(Vec::new()) };
    /// The layout that is refused, counted from the next one: 1 is the next, 0 none.
    static REFUSES: Cell<u32> = const { Cell::new(0) };
    /// Each batch told to a layout: the layout, the count, the stride.
    static BATCHES: RefCell<Vec<(usize, u64, u64)>> = const { RefCell::new(Vec::new()) };
    /// Which of its own questions the library answers with no: the name of the trait's function.
    static SAYS_NO: Cell<&'static str> = const { Cell::new("") };
    /// Whether the library fails to end things.
    static KEEPS: Cell<bool> = const { Cell::new(false) };
}

fn taken<T>(list: &'static std::thread::LocalKey<RefCell<Vec<T>>>) -> Vec<T> {
    list.with_borrow_mut(std::mem::take)
}

/// 0 when `handle`, which is its GPU's number plus one, is the current GPU's.
fn here(handle: P) -> c_int {
    let on = usize::try_from(current_device() + 1).expect("a GPU");
    if handle.addr() == on {
        0
    } else {
        FOREIGN
    }
}

unsafe extern "C" fn create(out: *mut P) -> c_int {
    let on = usize::try_from(current_device() + 1).expect("a GPU");
    // SAFETY: the handle's one writable pointer.
    unsafe { *out = std::ptr::without_provenance_mut(on) };
    0
}
fn end(what: &'static str) -> c_int {
    ENDED.with_borrow_mut(|e| e.push((what, current_device())));
    c_int::from(KEEPS.get())
}
unsafe extern "C" fn destroy(_: P) -> c_int {
    end("handle")
}
unsafe extern "C" fn desc_destroy(_: P) -> c_int {
    end("descriptor")
}
unsafe extern "C" fn layout_destroy(_: P) -> c_int {
    end("layout")
}
unsafe extern "C" fn desc_create(_: *mut P, _: c_int, _: c_int) -> c_int {
    0
}
unsafe extern "C" fn desc_set(_: P, _: c_int, _: C, _: usize) -> c_int {
    0
}
/// A layout is its number of columns.
unsafe extern "C" fn layout_create(out: *mut P, _: c_int, _: u64, cols: u64, _: i64) -> c_int {
    let left = REFUSES.get();
    REFUSES.set(left.saturating_sub(1));
    if left == 1 {
        return 9;
    }
    let cols = usize::try_from(cols).expect("columns");
    // SAFETY: the handle's one writable pointer.
    unsafe { *out = std::ptr::without_provenance_mut(cols) };
    0
}

#[rustfmt::skip]
unsafe extern "C" fn matmul(
    h: P, _: P, alpha: C, a: C, la: P, b: C, lb: P, beta: C, c: C, lc: P, d: P, ld: P, algo: C, ws: P, ws_len: usize, _: P,
) -> c_int {
    // SAFETY: the handle hands two readable `f32` and 64 readable bytes of algorithm.
    let (scalars, algo) = unsafe {
        ((alpha.cast::<f32>().read(), beta.cast::<f32>().read()), algo.cast::<[u64; 8]>().read_unaligned())
    };
    let asked = (scalars, [la, lb, lc, ld].map(|l| l.addr()), algo);
    RAN.with_borrow_mut(|r| r.push((asked, [a.addr(), b.addr(), c.addr(), d.addr()], (ws.addr(), ws_len))));
    here(h)
}

/// `why`, if the library says no to `question`.
fn no<E>(question: &str, why: E) -> Result<(), E> {
    if SAYS_NO.get() == question {
        Err(why)
    } else {
        Ok(())
    }
}

/// The library, whose algorithm check wants the workspace that its field says.
struct Pretend(u64);

const ENTRIES: LtEntries = LtEntries {
    create,
    destroy,
    matmul,
    desc_create,
    desc_set,
    desc_destroy,
    layout_create,
    layout_destroy,
};

// SAFETY: the entry points are this file's functions, which are always there and may be called from any thread.
unsafe impl LtLibrary for Pretend {
    const NAME: &'static str = "a pretend BLASLt";
    const TRANSPOSES: [c_int; 2] = [0, 1];
    fn entries(&self) -> &LtEntries {
        &ENTRIES
    }
    fn digest(&self) -> [u8; 32] {
        [7; 32]
    }
    fn may_make(&self) -> Result<(), FfiErr> {
        no("may_make", FfiErr::ClosureOutside("before".into()))
    }
    fn was_made(&self) -> Result<(), FfiErr> {
        no("was_made", FfiErr::ClosureOutside("after".into()))
    }
    fn takes(&self, _: &LibShape, _: &[u64; 8]) -> Result<(), VendorError> {
        no("takes", VendorError::NOT_SUPPORTED)
    }
    fn may_run(&self, _: &LibMatmul) -> Result<(), VendorError> {
        no("may_run", VendorError::NOT_SUPPORTED)
    }
    unsafe fn batch(&self, layout: P, count: u64, stride: u64) -> Result<(), VendorError> {
        BATCHES.with_borrow_mut(|b| b.push((layout.addr(), count, stride)));
        Ok(())
    }
    unsafe fn asks(&self, q: &LtQuestion<'_>) -> Result<u64, VendorError> {
        ASKED.with_borrow_mut(|a| a.push((q.scalars, q.layouts.map(|l| l.addr()), *q.algo)));
        VendorError::check(here(q.handle)).map(|()| self.0)
    }
}

/// The runtime of GPU `device`, which holds every address that these tests give a product: 16 MiB
/// from 0x1000, for its whole life. Without them each refusal here would be the memory's.
fn runtime(device: c_int) -> DriverRuntime {
    let syms = CoreSyms {
        pci_bus_id: another_gpu,
        ..fake_syms()
    };
    // SAFETY: the pretend driver's entry points all succeed and touch nothing.
    let rt = unsafe { DriverRuntime::new(syms, vec![], device) }.expect("a runtime");
    let at = std::ptr::with_exposed_provenance_mut(0x1000);
    // SAFETY: that memory is never touched, and the driver's `free` releases nothing.
    std::mem::forget(unsafe { DeviceBuffer::from_raw(&rt, at, 16 << 20) });
    rt
}

/// A handle on GPU `device`, whose library wants 4096 bytes, and the GPU's runtime.
fn on(device: c_int) -> (LtHandle<Pretend>, DriverRuntime) {
    let rt = runtime(device);
    set_current_device(device);
    let lt = LtHandle::blas_on(Arc::new(Pretend(4096)), rt.device_bind()).expect("a handle");
    (lt, rt)
}

/// A 16 x 16 product of 16-bit elements which adds to C and whose B, C and D take the row count as
/// columns.
fn template() -> LtTemplate {
    let of = |m_axis| LtTemplateMat {
        dtype: 14,
        rows: 16,
        cols: 16,
        ld: 16,
        m_axis,
    };
    let cols = of(LtRowAxis::Cols);
    LtTemplate {
        compute: 2,
        scale: 0,
        trans: [0, 0],
        beta: 1,
        mats: [of(LtRowAxis::Fixed), cols, cols, cols],
        batch: LibBatch::ONE,
    }
}

const ALGO: [u64; 8] = [7; 8];

fn admitted(lt: &LtHandle<Pretend>, rt: &DriverRuntime) -> LtPick {
    lt.admit_pick(&template(), (4, 8), &ALGO, 4096, rt)
        .expect("admitted")
}

/// A call at `m` rows with `ws` bytes of workspace.
fn call(m: u64, ws: u64) -> LibRun {
    LibRun {
        pick: 0,
        m,
        addrs: [0x1000, 0x2000, 0x3000, 0x4000],
        workspace: 0x9000,
        workspace_len: ws,
    }
}

/// **The library is asked at each row count of the bucket, and handed the call that was checked**:
/// with the pick's own beta, on the layouts of that row count, and at the call the pick's
/// algorithm, the call's operands and exactly its workspace.
#[test]
fn the_library_is_asked_and_handed_what_was_checked() {
    let (lt, rt) = on(0);
    let pick = admitted(&lt, &rt);
    let at = |m: usize| ((1.0, 1.0), [16, m, m, m], ALGO);
    assert_eq!(taken(&ASKED), [at(5), at(6), at(7), at(8)]);
    assert_eq!((pick.index(), pick.admitted().workspace()), (0, 4096));
    for m in [5, 8] {
        assert_eq!(
            lt.matmul_call(false, &pick, &call(m as u64, 8192), &rt),
            Ok(())
        );
        let handed = (at(m), [0x1000, 0x2000, 0x3000, 0x4000], (0x9000, 8192));
        assert_eq!(taken(&RAN), [handed], "at {m} rows");
    }
}

/// **A call outside its pick never reaches the library**: a pick that another handle admitted, a
/// row count beside the bucket, less workspace than the library reported, memory that the runtime
/// does not hold. Control: the call itself runs.
#[test]
fn a_call_outside_its_pick_is_refused() {
    let ((lt, rt), (other, others_rt)) = (on(0), on(0));
    let pick = admitted(&lt, &rt);
    let foreign = admitted(&other, &others_rt);
    let good = call(5, 4096);
    let far = LibRun {
        addrs: [0x1000, 0x2000, 0x3000, 0x4000_0000],
        ..good
    };
    assert_eq!(lt.matmul_call(false, &pick, &good, &rt), Ok(()), "control");
    assert_eq!(taken(&RAN).len(), 1);
    assert_eq!(
        lt.matmul_call(false, &foreign, &good, &rt),
        Err(WRONG),
        "a pick of another handle"
    );
    for (what, bad) in [
        ("below the bucket", call(4, 4096)),
        ("above the bucket", call(9, 4096)),
        ("a short workspace", call(5, 4095)),
        ("memory of nobody", far),
    ] {
        assert_eq!(
            lt.matmul_call(false, &pick, &bad, &rt),
            Err(WRONG),
            "{what}"
        );
    }
    assert_eq!(taken(&RAN), [], "a product ran");
}

/// **Nothing is admitted without the library's yes within the recorded bound**: a workspace above
/// it, an empty bucket, a null algorithm though this library takes any, scalars of another type, a
/// batch of one with a stride. Each leaves the pins as they were: the next pick is still the first.
#[test]
fn an_admission_that_is_refused_pins_nothing() {
    let (lt, rt) = on(0);
    let admit = |t: &LtTemplate, rows, algo, most| lt.admit_pick(t, rows, algo, most, &rt).err();
    let t = template();
    let other_scalars = LtTemplate { scale: 14, ..t };
    let strides = [0, 0, 0, 5];
    let odd = LtTemplate {
        batch: LibBatch { count: 1, strides },
        ..t
    };
    let refused = admit(&odd, (4, 8), &ALGO, 4096);
    assert_eq!(refused, Some(WRONG), "a batch of one with a stride");
    assert_eq!(admit(&t, (4, 8), &ALGO, 4095), Some(WRONG), "the bound");
    assert_eq!(admit(&t, (8, 8), &ALGO, 4096), Some(WRONG), "no rows");
    assert_eq!(
        admit(&t, (4, 8), &[0; 8], 4096),
        Some(WRONG),
        "no algorithm"
    );
    assert_eq!(admit(&other_scalars, (4, 8), &ALGO, 4096), Some(WRONG));
    assert_eq!(admitted(&lt, &rt).index(), 0);
}

/// **A call runs the algorithm that is pinned at the index it names, and no other.** Two picks are
/// pinned. A call that names the second and runs the first is refused, and so is an index that was
/// never pinned. Control: each runs under its own index.
#[test]
fn unpinned_algo_refused() {
    let (lt, rt) = on(0);
    let picks = [[7; 8], [9; 8]].map(|algo| {
        lt.admit_pick(&template(), (4, 8), &algo, 4096, &rt)
            .expect("admitted")
    });
    let named = |pick, of: usize| {
        let run = LibRun {
            pick,
            ..call(5, 4096)
        };
        lt.matmul_call(false, &picks[of], &run, &rt)
    };
    assert_eq!((named(0, 0), named(1, 1)), (Ok(()), Ok(())), "control");
    taken(&RAN);
    assert_eq!(
        (named(1, 0), named(0, 1), named(2, 1)),
        (Err(WRONG), Err(WRONG), Err(WRONG))
    );
    assert_eq!(taken(&RAN), [], "a product ran");
}

/// **Two GPUs driven from one thread: each question and each product has its own GPU current**,
/// whichever was current before. The library refuses another GPU's handle.
#[test]
fn two_ranks_on_one_thread_bind_before_every_pinned_call() {
    let ranks = [on(0), on(1)];
    for i in [1, 0, 1, 0] {
        let (lt, rt) = &ranks[i];
        let other = c_int::from(i == 0);
        set_current_device(other);
        let pick = admitted(lt, rt);
        set_current_device(other);
        let run = LibRun {
            pick: pick.index(),
            ..call(5, 4096)
        };
        assert_eq!(lt.matmul_call(false, &pick, &run, rt), Ok(()), "GPU {i}");
    }
}

/// **The stream of another GPU is refused before the library**, at an admission and at a product.
/// Control: the handle's own.
#[test]
fn another_devices_stream_is_refused_before_the_vendor() {
    let ((lt, rt), other) = (on(1), runtime(0));
    let pick = admitted(&lt, &rt);
    assert_eq!(
        lt.matmul_call(false, &pick, &call(5, 4096), &rt),
        Ok(()),
        "control"
    );
    taken(&ASKED);
    taken(&RAN);
    let refused = lt.admit_pick(&template(), (4, 8), &ALGO, 4096, &other);
    assert_eq!(refused.err(), Some(WRONG));
    assert_eq!(
        lt.matmul_call(false, &pick, &call(5, 4096), &other),
        Err(WRONG)
    );
    assert_eq!((taken(&ASKED), taken(&RAN)), (vec![], vec![]));
}

/// **A second GPU's handle on the same library** has its own GPU, serial and pins, and the
/// library's digest. Its pick runs on it, and the first handle refuses that pick.
#[test]
fn a_second_rank_gets_its_own_handle_on_the_same_library() {
    let ((lt, rt), second_rt) = (on(0), runtime(1));
    set_current_device(1);
    let second = lt.blas_like(second_rt.device_bind()).expect("a handle");
    assert_eq!(second.library_digest(), lt.library_digest());
    let pick = admitted(&second, &second_rt);
    assert_eq!(
        second.matmul_call(false, &pick, &call(5, 4096), &second_rt),
        Ok(())
    );
    assert_eq!(
        lt.matmul_call(false, &pick, &call(5, 4096), &rt),
        Err(WRONG)
    );
}

/// **What was made for a question or for a product that is refused is ended**: with the third
/// layout refused, the two made before it and the descriptor. An admission ends all that it made
/// for each row count; a product that runs keeps its own for the next.
#[test]
fn a_refused_shape_destroys_what_it_made() {
    let (lt, rt) = on(0);
    let half = [("layout", 0), ("layout", 0), ("descriptor", 0)];
    let whole = [
        ("layout", 0),
        ("layout", 0),
        ("layout", 0),
        ("layout", 0),
        ("descriptor", 0),
    ];
    let refused = VendorError::check(9).err();
    REFUSES.set(3);
    let got = lt.admit_pick(&template(), (4, 5), &ALGO, 4096, &rt);
    assert_eq!((got.err(), taken(&ENDED)), (refused, half.to_vec()));
    let pick = lt
        .admit_pick(&template(), (4, 6), &ALGO, 4096, &rt)
        .expect("admitted");
    assert_eq!(taken(&ENDED), [whole, whole].concat());
    REFUSES.set(3);
    let got = lt.matmul_call(false, &pick, &call(5, 4096), &rt);
    assert_eq!((got.err(), taken(&ENDED)), (refused, half.to_vec()));
    assert_eq!(lt.matmul_call(false, &pick, &call(5, 4096), &rt), Ok(()));
    assert_eq!(lt.matmul_call(false, &pick, &call(5, 4096), &rt), Ok(()));
    assert_eq!(taken(&ENDED), [], "the shape that ran is kept");
    set_current_device(1);
    drop(lt);
    let all = [&whole[..], &[("handle", 0)]].concat();
    assert_eq!(taken(&ENDED), all, "with the handle, on its own GPU");
}

/// **What the vendor's own checks refuse is refused**: a product that its library does not take,
/// before a descriptor is made, at an admission and at a call; a product that it may not be handed,
/// at the call; a handle, before it is made, and one that was made, which is ended at once.
#[test]
fn what_the_vendors_own_checks_refuse_is_refused() {
    let (lt, rt) = on(0);
    let pick = admitted(&lt, &rt);
    taken(&ENDED);
    let unsupported = Some(VendorError::NOT_SUPPORTED);
    SAYS_NO.set("takes");
    let got = lt.admit_pick(&template(), (4, 8), &ALGO, 4096, &rt);
    assert_eq!((got.err(), taken(&ENDED)), (unsupported, vec![]));
    for question in ["takes", "may_run"] {
        SAYS_NO.set(question);
        let got = lt.matmul_call(false, &pick, &call(5, 4096), &rt);
        assert_eq!(
            (got.err(), taken(&ENDED)),
            (unsupported, vec![]),
            "{question}"
        );
    }
    assert_eq!(taken(&RAN), [], "a product ran");
    for (question, ended) in [("may_make", vec![]), ("was_made", vec![("handle", 0)])] {
        SAYS_NO.set(question);
        assert!(lt.blas_like(rt.device_bind()).is_err(), "{question}");
        assert_eq!(taken(&ENDED), ended, "{question}");
    }
    SAYS_NO.set("");
    assert!(lt.blas_like(rt.device_bind()).is_ok(), "control");
}

/// **A batch is told to every layout, each with its own operand's stride**, for the question and
/// for the product. Control: a plain product tells none.
#[test]
fn a_batch_is_told_to_every_layout() {
    let (lt, rt) = on(0);
    let batch = LibBatch {
        count: 16,
        strides: [256, 300, 400, 500],
    };
    let t = LtTemplate {
        batch,
        ..template()
    };
    let told = [(16, 16, 256), (5, 16, 300), (5, 16, 400), (5, 16, 500)];
    let pick = lt
        .admit_pick(&t, (4, 5), &ALGO, 4096, &rt)
        .expect("admitted");
    assert_eq!(taken(&BATCHES), told, "for the question");
    assert_eq!(lt.matmul_call(false, &pick, &call(5, 4096), &rt), Ok(()));
    assert_eq!(taken(&BATCHES), told, "for the product");
    admitted(&lt, &rt);
    assert_eq!(taken(&BATCHES), [], "control: a plain product");
}

/// **A matrix that no library can be told of is refused, and all that was made for it is ended**: a
/// type of no known size, no rows, no columns, a leading dimension below the rows, and one that is
/// no `i64`. Control: the same product as it is.
#[test]
fn a_matrix_that_is_none_is_refused() {
    let (lt, rt) = on(0);
    let fixed = template().mats[0];
    let with = |first: LtTemplateMat| {
        let mut t = template();
        t.mats[0] = first;
        lt.admit_pick(&t, (4, 5), &ALGO, 4096, &rt).err()
    };
    assert_eq!(with(fixed), None, "control");
    taken(&ASKED);
    taken(&ENDED);
    for (what, bad) in [
        ("the type", LtTemplateMat { dtype: 99, ..fixed }),
        ("no rows", LtTemplateMat { rows: 0, ..fixed }),
        ("no columns", LtTemplateMat { cols: 0, ..fixed }),
        (
            "a short leading dimension",
            LtTemplateMat { ld: 15, ..fixed },
        ),
        (
            "a leading dimension beyond `i64`",
            LtTemplateMat {
                ld: 1 << 63,
                ..fixed
            },
        ),
    ] {
        assert_eq!(with(bad), Some(WRONG), "{what}");
        assert_eq!(taken(&ENDED), [("descriptor", 0)], "{what}");
    }
    assert_eq!(taken(&ASKED), [], "the library was asked");
}

/// **A handle that may still exist keeps its GPU claimed**, though its runtime closed before: when
/// its GPU cannot be made current as it drops, so that it is leaked, and when its end fails.
/// Control: a handle that ended lets the GPU go.
#[test]
fn a_leaked_handle_keeps_its_gpu() {
    let _alone = no_child_starts();
    for (device, no_bind, no_end) in [(2, false, false), (3, true, false), (4, false, true)] {
        // SAFETY: the pretend driver's entry points all succeed and touch nothing.
        let open = || unsafe { DriverRuntime::new(fake_syms(), vec![], device) };
        let rt = open().expect("a runtime");
        set_current_device(device);
        let lt = LtHandle::blas_on(Arc::new(Pretend(0)), rt.device_bind()).expect("a handle");
        drop(rt);
        set_current_device(0);
        fail_set_device(no_bind);
        KEEPS.set(no_end);
        drop(lt);
        fail_set_device(false);
        KEEPS.set(false);
        let held = matches!(
            open(),
            Err(FfiErr::GpuNotClaimed {
                why: GpuClaimRefusal::Held,
                ..
            })
        );
        assert_eq!(held, no_bind || no_end, "GPU {device}");
    }
}
