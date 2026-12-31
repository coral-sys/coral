//! What cuBLASLt is asked and told, by its own table, and what it is not handed. The handle around
//! it is tested once for both vendors, in `tests/ffi-fakes/tests/blaslt.rs`.
use super::*;
use coral_driver_ffi::{LibBatch, LibMatrix};
use coral_tcb::digest::sha256;
use std::cell::{Cell, RefCell};

const WRONG: VendorError = VendorError::INVALID_VALUE;

thread_local! {
    /// What the algorithm check was given: the handle, the descriptor, the four layouts, the
    /// algorithm.
    static ASKED: RefCell<Vec<([usize; 6], [u64; 8])>> = const { RefCell::new(Vec::new()) };
    /// The status that it returns, and the state that it writes.
    static SAYS: Cell<(c_int, c_int)> = const { Cell::new((0, 0)) };
    /// Each attribute set: the layout, the attribute, the value, its bytes.
    static SET: RefCell<Vec<(usize, c_int, i64, usize)>> = const { RefCell::new(Vec::new()) };
}

unsafe extern "C" fn no_handle(_: *mut P) -> c_int {
    1
}
unsafe extern "C" fn none(_: P) -> c_int {
    1
}
unsafe extern "C" fn no_desc(_: *mut P, _: c_int, _: c_int) -> c_int {
    1
}
unsafe extern "C" fn no_layout(_: *mut P, _: c_int, _: u64, _: u64, _: i64) -> c_int {
    1
}
#[rustfmt::skip]
unsafe extern "C" fn no_product(
    _: P, _: P, _: *const c_void, _: *const c_void, _: P, _: *const c_void, _: P, _: *const c_void, _: *const c_void, _: P, _: P, _: P, _: *const c_void, _: P, _: usize, _: P,
) -> c_int {
    1
}
unsafe extern "C" fn set(l: P, id: c_int, v: *const c_void, len: usize) -> c_int {
    // SAFETY: the binding hands `len` readable bytes.
    let v = unsafe {
        match len {
            4 => i64::from(v.cast::<i32>().read_unaligned()),
            _ => v.cast::<i64>().read_unaligned(),
        }
    };
    SET.with_borrow_mut(|s| s.push((l.addr(), id, v, len)));
    0
}
#[rustfmt::skip]
unsafe extern "C" fn check(h: P, desc: P, a: P, b: P, c: P, d: P, algo: *const c_void, r: *mut HeuristicResult) -> c_int {
    // SAFETY: 64 readable bytes of algorithm and one writable result.
    unsafe {
        ASKED.with_borrow_mut(|x| x.push(([h, desc, a, b, c, d].map(|p| p.addr()), algo.cast::<[u64; 8]>().read_unaligned())));
        (*r).workspace_size = 4096;
        (*r).state = SAYS.get().1;
    }
    SAYS.get().0
}

fn library() -> CublasLt {
    let entries = LtEntries {
        create: no_handle,
        destroy: none,
        matmul: no_product,
        desc_create: no_desc,
        desc_set: set,
        desc_destroy: none,
        layout_create: no_layout,
        layout_destroy: none,
    };
    CublasLt {
        entries,
        layout_set: set,
        algo_check: check,
        digest: [0; 32],
        _lib: Lib::Soname(LoadedLibrary::open("libc.so.6").expect("libc")),
    }
}

fn at(n: usize) -> P {
    std::ptr::without_provenance_mut(n)
}

/// **The library is asked with everything in its place**, and its answer is the workspace. Refused:
/// a status of the call, and a state inside the result of a call that succeeded.
#[test]
fn the_library_is_asked_with_everything_in_its_place() {
    let lt = library();
    let algo = [1, 2, 3, 4, 5, 6, 7, 8];
    let q = LtQuestion {
        handle: at(1),
        desc: at(2),
        layouts: [3, 4, 5, 6].map(at),
        scalars: (1.0, 1.0),
        algo: &algo,
    };
    // SAFETY: the pretend library reads its arguments as numbers alone.
    let ask = |says| {
        SAYS.set(says);
        unsafe { lt.asks(&q) }.map_err(VendorError::code)
    };
    assert_eq!(ask((0, 0)), Ok(4096));
    let asked = ASKED.with_borrow_mut(std::mem::take);
    assert_eq!(asked, [([1, 2, 3, 4, 5, 6], algo)]);
    assert_eq!((ask((7, 0)), ask((0, 15))), (Err(7), Err(15)));
}

/// **A batch is told to the layout as its count and its stride**, each in the attribute's own
/// length. One that an attribute cannot carry is refused, and nothing is set.
#[test]
fn a_batch_is_set_on_the_layout() {
    let lt = library();
    // SAFETY: the pretend library reads its arguments as numbers alone.
    let batch = |count, stride| unsafe { lt.batch(at(9), count, stride) };
    assert_eq!(batch(16, 1 << 40), Ok(()));
    let told = SET.with_borrow_mut(std::mem::take);
    assert_eq!(told, [(9, 5, 16, 4), (9, 6, 1 << 40, 8)]);
    assert_eq!(
        (batch(1 << 31, 1), batch(2, 1 << 63)),
        (Err(WRONG), Err(WRONG))
    );
    assert_eq!(SET.with_borrow_mut(std::mem::take), []);
}

const MAT: LibMatrix = LibMatrix {
    dtype: 14,
    rows: 16,
    cols: 16,
    ld: 16,
};

/// A transpose that is neither `CUBLAS_OP_N` nor `CUBLAS_OP_T` is refused, for A and for B.
#[test]
fn a_product_that_the_library_does_not_know_is_refused() {
    let lt = library();
    let takes = |a, b| lt.takes(&([68, 0, a, b], [MAT; 4], LibBatch::ONE), &[7; 8]);
    assert_eq!((takes(0, 1), takes(1, 0)), (Ok(()), Ok(())));
    assert_eq!((takes(2, 0), takes(0, -1)), (Err(WRONG), Err(WRONG)));
}

/// A product whose D is `d`, with its operands at `addrs` and its workspace at `workspace`.
fn product(d: LibMatrix, addrs: [u64; 4], workspace: u64) -> LibMatmul {
    LibMatmul {
        compute: 68,
        scale: 0,
        trans_a: 0,
        trans_b: 0,
        beta: 0,
        mats: [
            LibMatrix { ld: 17, ..MAT },
            LibMatrix { ld: 17, ..MAT },
            d,
            d,
        ],
        addrs,
        batch: LibBatch::ONE,
        algo: [7; 8],
        workspace,
        workspace_len: 64,
    }
}

/// **The D on which cuBLASLt faulted an H100 is refused, and nothing else**: 16-bit elements with
/// an odd leading dimension. Accepted: an even one, 32-bit and 8-bit elements at an odd one, and an
/// odd A and B (`product`'s own).
#[test]
fn only_a_16_bit_d_with_an_odd_leading_dimension_is_refused() {
    let lt = library();
    let runs = |dtype, ld| {
        let d = LibMatrix { dtype, ld, ..MAT };
        lt.may_run(&product(d, [0x10, 0x20, 0x30, 0x30], 0x100))
    };
    for (dtype, ld) in [(14, 49), (2, 41)] {
        assert_eq!(runs(dtype, ld), Err(WRONG), "type {dtype}, ld {ld}");
    }
    for (dtype, ld) in [(14, 48), (14, 50), (2, 42), (0, 49), (28, 49)] {
        assert_eq!(runs(dtype, ld), Ok(()), "type {dtype}, ld {ld}");
    }
}

/// cuBLASLt's two alignments are refused before the call, each with the library's own status.
/// Control: an aligned product passes, and so does one with no workspace.
#[test]
fn a_product_with_an_address_off_its_alignment_is_refused() {
    let lt = library();
    let runs = |addrs, workspace| {
        let got = lt.may_run(&product(MAT, addrs, workspace));
        got.map_err(|e| e.code().cast_signed())
    };
    let good = [0x10, 0x20, 0x30, 0x30];
    assert_eq!((runs(good, 0x100), runs(good, 0)), (Ok(()), Ok(())));
    assert_eq!(runs(good, 0x140), Err(WORKSPACE_MISALIGNED));
    assert_eq!(
        runs([0x10, 0x28, 0x30, 0x30], 0x100),
        Err(OPERAND_MISALIGNED)
    );
}

/// **Only bytes whose SHA-256 is the pin are loaded.** Bytes of another digest are refused before
/// any load, and the error names both digests (negative control). Bytes that match their pin go on
/// to the load, which fails here because they are no library, so that refusal is the loader's and
/// not the pin's.
#[test]
fn only_the_pinned_bytes_are_loaded() {
    let code = b"not a shared library";
    let other = sha256(b"the pinned library");
    match CublasLt::require_pinned(code, &other) {
        Err(FfiErr::PinMismatch { expected, got }) => {
            assert_eq!((expected, got), (other, sha256(code)));
        }
        Err(e) => panic!("refused for another reason: {e}"),
        Ok(_) => panic!("bytes of another digest loaded"),
    }
    match CublasLt::require_pinned(code, &sha256(code)) {
        Err(FfiErr::PinMismatch { .. }) => panic!("matching bytes refused by the pin"),
        Err(_) => {}
        Ok(_) => panic!("bytes that are no library loaded"),
    }
}
