//! **What each vendor's BLASLt is called with, call by call** (compiled only with
//! `--cfg coral_fake_driver`): a pretend library writes down every call that a handle makes in its
//! life, in order, with every argument, and the driver's `set_device` beside them. Both vendors go
//! through the same steps (`VendorBlas`): an admission at two row counts, a product twice, one more
//! by the way of a recorded call, a second handle on another GPU, a layout that the library
//! refuses, at an admission and at a product, and the teardown. The lists are the two files in
//! `blaslt_calls/`. So a change of the bindings that calls the library otherwise, in another order
//! or with an argument more, less or in another place, is seen here.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]

use std::cell::{Cell, RefCell};
use std::ffi::{c_int, c_void};
use std::fmt::Write;
use std::sync::Arc;

use coral_driver_cuda::cublaslt::{CublasLt, CublasLtEntries};
use coral_driver_cuda::LiveCudaFfi;
use coral_driver_hip::hipblaslt::{HipblasLt, HipblasLtEntries};
use coral_driver_hip::LiveHipFfi;
use coral_fake_driver::without_loader_variables;
use coral_driver_ffi::blaslt::{LtEntries, LtHandle, LtMatmul};
use coral_driver_ffi::gpu::VendorBlas;
use coral_driver_ffi::{
    CoreSyms, LibBatch, LibRun, LoadedLibrary, LtRowAxis, LtTemplate, LtTemplateMat,
};
use coral_ffi_fakes::recorder::{instantiate, recording_syms, remove_edges};
use coral_ffi_fakes::test_support::{another_gpu, set_current_device};
use coral_ffi_fakes::cuda;

type P = *mut c_void;
type C = *const c_void;

/// The workspace that the library asks for, in bytes.
const NEED: usize = 512;
/// The library's refusal of a layout.
const REFUSED: c_int = 9;

thread_local! {
    static SAID: RefCell<String> = const { RefCell::new(String::new()) };
    /// How many things the library made, and the memory that the operands lie in.
    static MADE: Cell<usize> = const { Cell::new(0) };
    static MEMORY: Cell<usize> = const { Cell::new(0) };
    /// The layout that the library refuses, counted from the next one: 1 is the next, 0 none.
    static REFUSES: Cell<u32> = const { Cell::new(0) };
}

fn say(line: std::fmt::Arguments<'_>) {
    SAID.with_borrow_mut(|s| writeln!(s, "{line}").expect("text"));
}

/// Makes a thing: its number stands for it in the list.
fn make(out: *mut P, what: std::fmt::Arguments<'_>) -> c_int {
    let n = MADE.get() + 1;
    MADE.set(n);
    // SAFETY: the binding's one writable pointer.
    unsafe { *out = std::ptr::without_provenance_mut(n) };
    say(format_args!("#{n} = {what}"));
    0
}

/// An address inside the operands' memory, from its start; nothing for a null pointer.
fn at(p: C) -> String {
    match p.addr() {
        0 => "null".to_string(),
        a => format!("{:+#x}", a.wrapping_sub(MEMORY.get())),
    }
}

/// `n` words of an algorithm.
fn words(p: C, n: usize) -> String {
    // SAFETY: the binding hands as many readable words as its vendor's algorithm has.
    let w: Vec<u64> = (0..n)
        .map(|i| unsafe { p.cast::<u64>().add(i).read_unaligned() })
        .collect();
    format!("{w:?}")
}

fn scalar(p: C) -> f32 {
    // SAFETY: the binding hands one readable `f32`.
    unsafe { p.cast::<f32>().read_unaligned() }
}

extern "C" fn set_device(d: c_int) -> c_int {
    say(format_args!("on GPU {d}"));
    set_current_device(d);
    0
}

unsafe extern "C" fn create(out: *mut P) -> c_int {
    make(out, format_args!("handle"))
}
unsafe extern "C" fn destroy(h: P) -> c_int {
    say(format_args!("handle #{} ends", h.addr()));
    0
}
unsafe extern "C" fn desc_create(out: *mut P, compute: c_int, scale: c_int) -> c_int {
    make(
        out,
        format_args!("descriptor, compute {compute}, scale {scale}"),
    )
}
unsafe extern "C" fn desc_destroy(d: P) -> c_int {
    say(format_args!("descriptor #{} ends", d.addr()));
    0
}
unsafe extern "C" fn layout_create(out: *mut P, ty: c_int, rows: u64, cols: u64, ld: i64) -> c_int {
    let left = REFUSES.get();
    REFUSES.set(left.saturating_sub(1));
    if left == 1 {
        say(format_args!("a layout is refused"));
        return REFUSED;
    }
    make(
        out,
        format_args!("layout, type {ty}, {rows} x {cols}, ld {ld}"),
    )
}
unsafe extern "C" fn layout_destroy(l: P) -> c_int {
    say(format_args!("layout #{} ends", l.addr()));
    0
}

/// An attribute's value, by its length.
fn value(v: C, len: usize) -> i64 {
    // SAFETY: the binding hands `len` readable bytes.
    unsafe {
        match len {
            4 => i64::from(v.cast::<i32>().read_unaligned()),
            _ => v.cast::<i64>().read_unaligned(),
        }
    }
}
unsafe extern "C" fn desc_set(d: P, id: c_int, v: C, len: usize) -> c_int {
    say(format_args!(
        "descriptor #{}: attribute {id} = {} in {len} bytes",
        d.addr(),
        value(v, len)
    ));
    0
}
unsafe extern "C" fn layout_set(l: P, id: c_int, v: C, len: usize) -> c_int {
    say(format_args!(
        "layout #{}: attribute {id} = {} in {len} bytes",
        l.addr(),
        value(v, len)
    ));
    0
}

/// The product, whose algorithm has `WORDS` words.
#[rustfmt::skip]
unsafe extern "C" fn matmul<const WORDS: usize>(
    h: P, d: P, alpha: C, a: C, la: P, b: C, lb: P, beta: C, c: C, lc: P, out: P, ld: P, algo: C, ws: P, ws_len: usize, on: P,
) -> c_int {
    say(format_args!(
        "product: handle #{}, descriptor #{}, {} A {} #{}, B {} #{}, {} C {} #{}, D {} #{}, algorithm {}, workspace {} of {ws_len}, {}",
        h.addr(), d.addr(), scalar(alpha), at(a), la.addr(), at(b), lb.addr(), scalar(beta), at(c), lc.addr(), at(out), ld.addr(),
        words(algo, WORDS), at(ws), if on.is_null() { "no stream" } else { "on a stream" },
    ));
    0
}

/// `cublasLtMatmulAlgoCheck`: the workspace stands behind the algorithm's eight words in the
/// result.
#[rustfmt::skip]
unsafe extern "C" fn asked_cuda(h: P, d: P, a: P, b: P, c: P, out: P, algo: C, result: P) -> c_int {
    say(format_args!(
        "asked: handle #{}, descriptor #{}, layouts #{} #{} #{} #{}, algorithm {}",
        h.addr(), d.addr(), a.addr(), b.addr(), c.addr(), out.addr(), words(algo, 8),
    ));
    // SAFETY: the binding's one writable `cublasLtMatmulHeuristicResult_t`.
    unsafe { result.cast::<usize>().add(8).write(NEED) };
    0
}

/// `hipblaslt_ext::matmulIsAlgoSupported`.
#[rustfmt::skip]
unsafe extern "C-unwind" fn asked_hip(
    h: P, d: P, alpha: C, a: P, b: P, beta: C, c: P, out: P, algo: P, need: *mut usize,
) -> c_int {
    say(format_args!(
        "asked: handle #{}, descriptor #{}, {} A #{} B #{}, {} C #{} D #{}, algorithm {}",
        h.addr(), d.addr(), scalar(alpha), a.addr(), b.addr(), scalar(beta), c.addr(), out.addr(), words(algo, 3),
    ));
    // SAFETY: the binding's one writable word.
    unsafe { *need = NEED };
    0
}

/// The entry points that both libraries have, with `matmul` for the vendor's length of an
/// algorithm.
fn shared(matmul: LtMatmul) -> LtEntries {
    LtEntries {
        create,
        destroy,
        matmul,
        desc_create,
        desc_set,
        desc_destroy,
        layout_create,
        layout_destroy,
    }
}

fn hold() -> LoadedLibrary {
    LoadedLibrary::open("libm.so.6").expect("a system library to hold")
}

/// The file that stands for the library: it is checked against its pin and never loaded.
const FILE: &[u8] = b"a stand-in library";

/// A product `16 x 16` times `16 x m`, 16-bit elements, which adds to C.
fn product(compute: i32, trans: [i32; 2], batch: LibBatch) -> LtTemplate {
    let of = |ld, m_axis| LtTemplateMat {
        dtype: 14,
        rows: 16,
        cols: 16,
        ld,
        m_axis,
    };
    LtTemplate {
        compute,
        scale: 0,
        trans,
        beta: 1,
        mats: [
            of(16, LtRowAxis::Fixed),
            of(18, LtRowAxis::Cols),
            of(20, LtRowAxis::Cols),
            of(22, LtRowAxis::Cols),
        ],
        batch,
    }
}

/// Leads a handle of `V`'s library through its life and gives what the library was told. `gpus` are
/// two GPUs, `library` is the vendor's.
fn life<V: VendorBlas>(
    mut gpus: [V; 2],
    library: V::Library,
    t: &LtTemplate,
    algo: [u64; 8],
) -> String {
    let memory = gpus[0].rt_mut().malloc(1 << 20).expect("memory");
    let base = memory.addr();
    MEMORY.set(usize::try_from(base).expect("an address"));
    SAID.take();
    gpus[0].rt().bind_device().expect("GPU 0");
    let bind = gpus[0].rt().device_bind();
    let lib = LtHandle::blas_on(Arc::new(library), bind).expect("a handle");
    let run = |m| LibRun {
        pick: 0,
        m,
        addrs: [0x1_0000, 0x2_0000, 0x3_0000, 0x4_0000].map(|x| base + x),
        workspace: base + 0x5_0000,
        workspace_len: 768,
    };
    say(format_args!("-- a layout is refused at an admission"));
    REFUSES.set(3);
    let refused = lib.admit_pick(t, (4, 6), &algo, 1024, gpus[0].rt()).err();
    assert_eq!(refused.map(|e| e.code()), Some(REFUSED.cast_unsigned()));
    say(format_args!("-- an admission at 5 and 6 rows"));
    let pick = lib
        .admit_pick(t, (4, 6), &algo, 1024, gpus[0].rt())
        .expect("admitted");
    assert_eq!(
        (pick.index(), pick.admitted().workspace()),
        (0, NEED as u64)
    );
    say(format_args!("-- a product, whose third layout is refused"));
    REFUSES.set(3);
    let refused = lib.matmul_call(false, &pick, &run(6), gpus[0].rt()).err();
    assert_eq!(refused.map(|e| e.code()), Some(REFUSED.cast_unsigned()));
    say(format_args!("-- the same product, twice"));
    for _ in 0..2 {
        lib.matmul_call(false, &pick, &run(6), gpus[0].rt())
            .expect("a product");
    }
    // The same shape again: a handle ends the shapes that it kept in no order.
    say(format_args!("-- once more, by the way of a recorded call"));
    lib.matmul_call(true, &pick, &run(6), gpus[0].rt())
        .expect("a recorded product");
    say(format_args!("-- a second handle, on GPU 1"));
    gpus[1].rt().bind_device().expect("GPU 1");
    let second = lib.blas_like(gpus[1].rt().device_bind()).expect("a handle");
    assert_eq!(second.library_digest(), lib.library_digest());
    let pick = second
        .admit_pick(t, (4, 5), &algo, 1024, gpus[1].rt())
        .expect("admitted");
    assert_eq!(pick.index(), 0);
    say(format_args!("-- the first handle ends"));
    drop(lib);
    say(format_args!("-- the second handle ends"));
    drop(second);
    let said = SAID.take();
    drop(memory);
    said
}

/// The driver's entry points, each GPU with an address of its own on the bus.
fn noted(mut s: CoreSyms) -> CoreSyms {
    s.set_device = set_device;
    s.pci_bus_id = another_gpu;
    s
}

/// The first line in which the two lists differ stands in the message.
fn same(got: &str, want: &str) {
    let lines = || got.lines().zip(want.lines()).enumerate();
    let first = lines().find(|(_, (g, w))| g != w);
    assert!(
        got == want,
        "first difference: {first:?}\nthe whole list:\n{got}"
    );
}

#[test]
fn hipblaslt_is_called_as_written_down() {
    // The pinned tree is refused while a loader variable is set, as for a real open.
    if !without_loader_variables("hipblaslt_is_called_as_written_down").expect("the child passes") {
        return;
    }
    let gpus = [0, 1].map(|d| {
        // SAFETY: the recorder's entry points have HIP's signatures and write only their out-pointers.
        unsafe {
            LiveHipFfi::with_syms(
                hold(),
                noted(recording_syms()),
                instantiate,
                remove_edges,
                d,
            )
        }
        .expect("a runtime")
    });
    let e = HipblasLtEntries {
        shared: shared(matmul::<3>),
        algo_check: asked_hip,
    };
    let files = [("lib.so", FILE, coral_tcb::digest::sha256(FILE))];
    // SAFETY: each has the signature of its field and writes only its out-pointers.
    let library = unsafe { HipblasLt::with_entries(e, &files, hold()) }.expect("the library");
    let t = product(2, [111, 112], LibBatch::ONE);
    let said = life(gpus, library, &t, [7, 8, 9, 0, 0, 0, 0, 0]);
    same(&said, HIP);
}

#[test]
fn cublaslt_is_called_as_written_down() {
    let gpus = [0, 1].map(|d| {
        // SAFETY: the fake's entry points have CUDA's signatures and write only their out-pointers.
        unsafe {
            LiveCudaFfi::with_syms(hold(), noted(cuda::recording_syms()), cuda::instantiate, d)
        }
        .expect("a runtime")
    });
    let e = CublasLtEntries {
        shared: shared(matmul::<8>),
        layout_set,
        algo_check: asked_cuda,
    };
    let pin = coral_tcb::digest::sha256(FILE);
    // SAFETY: each has the signature of its field and writes only its out-pointers.
    let library = unsafe { CublasLt::with_entries(e, FILE, &pin, hold()) }.expect("the library");
    let batch = LibBatch {
        count: 2,
        strides: [512, 1024, 1024, 1024],
    };
    let t = product(68, [0, 1], batch);
    let said = life(gpus, library, &t, [1, 2, 3, 4, 5, 6, 7, 8]);
    same(&said, CUDA);
}

const HIP: &str = include_str!("blaslt_calls/hipblaslt.txt");
const CUDA: &str = include_str!("blaslt_calls/cublaslt.txt");
