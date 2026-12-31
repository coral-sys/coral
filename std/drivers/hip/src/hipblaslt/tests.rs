//! What hipBLASLt is asked, by its own table, and what it does not take. The handle around it is
//! tested once for both vendors, in `tests/ffi-fakes/tests/blaslt.rs`.
use super::*;
use coral_driver_ffi::{LibBatch, LibMatrix, LoaderEnv};
use coral_tcb::digest::sha256;
use std::cell::{Cell, RefCell};

const WRONG: VendorError = VendorError::INVALID_VALUE;

/// What the algorithm check was given: the handle, the descriptor and the four layouts, alpha and
/// beta, the algorithm's three words.
type Asked = ([usize; 6], (f32, f32), [u64; 3]);

thread_local! {
    static ASKED: RefCell<Vec<Asked>> = const { RefCell::new(Vec::new()) };
    /// The status that it returns, and whether it writes another algorithm.
    static SAYS: Cell<(c_int, bool)> = const { Cell::new((0, false)) };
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
unsafe extern "C" fn no_set(_: P, _: c_int, _: C, _: usize) -> c_int {
    1
}
#[rustfmt::skip]
unsafe extern "C" fn no_product(
    _: P, _: P, _: C, _: C, _: P, _: C, _: P, _: C, _: C, _: P, _: P, _: P, _: C, _: P, _: usize, _: P,
) -> c_int {
    1
}
#[rustfmt::skip]
unsafe extern "C-unwind" fn check(
    h: P, desc: P, alpha: C, a: P, b: P, beta: C, c: P, d: P, algo: *mut c_void, need: *mut usize,
) -> c_int {
    let (status, writes) = SAYS.get();
    // SAFETY: two readable `f32`, 24 writable bytes of algorithm and one writable word.
    unsafe {
        let words = algo.cast::<[u64; 3]>();
        let scalars = (alpha.cast::<f32>().read(), beta.cast::<f32>().read());
        ASKED.with_borrow_mut(|x| x.push(([h, desc, a, b, c, d].map(|p| p.addr()), scalars, words.read())));
        if writes {
            (*words)[2] += 1;
        }
        *need = 4096;
    }
    status
}

fn library() -> HipblasLt {
    let bytes = b"a pinned file".to_vec();
    let pin = PinnedBytes::check(&bytes, &sha256(&bytes)).expect("pinned");
    let tree = PinnedTree::build_with_env(&[("x", &pin)], &LoaderEnv::default()).expect("tree");
    HipblasLt {
        entries: LtEntries {
            create: no_handle,
            destroy: none,
            matmul: no_product,
            desc_create: no_desc,
            desc_set: no_set,
            desc_destroy: none,
            layout_create: no_layout,
            layout_destroy: none,
        },
        algo_check: check,
        digest: [0; 32],
        _tree: tree,
        _lib: LoadedLibrary::open("libc.so.6").expect("libc"),
    }
}

/// **The library is asked with everything in its place, the product's own beta too**, and its
/// answer is the workspace. Refused: a status of the call, and an answer that changed the
/// algorithm.
#[test]
fn the_library_is_asked_with_everything_in_its_place() {
    let lt = library();
    let at = |n: usize| -> P { std::ptr::without_provenance_mut(n) };
    let ask = |beta: f32, says| {
        SAYS.set(says);
        let q = LtQuestion {
            handle: at(1),
            desc: at(2),
            layouts: [3, 4, 5, 6].map(at),
            scalars: (1.0, beta),
            algo: &[7, 8, 9, 0, 0, 0, 0, 0],
        };
        // SAFETY: the pretend library reads its pointers as numbers, but for the scalars, the algorithm and the workspace.
        unsafe { lt.asks(&q) }.map_err(VendorError::code)
    };
    assert_eq!(
        (ask(0.0, (0, false)), ask(1.0, (0, false))),
        (Ok(4096), Ok(4096))
    );
    let asked = |beta| ([1, 2, 3, 4, 5, 6], (1.0, beta), [7, 8, 9]);
    assert_eq!(
        ASKED.with_borrow_mut(std::mem::take),
        [asked(0.0), asked(1.0)]
    );
    assert_eq!(ask(0.0, (3, false)), Err(3), "the library's own refusal");
    assert_eq!(ask(0.0, (0, true)), Err(WRONG.code()), "another algorithm");
}

/// **A batch is refused**, since a layout is not told of one, and so is an algorithm that has more
/// than a `hipblasLtMatmulAlgo_t`'s three words: each later word that is not zero.
#[test]
fn a_batch_and_an_algorithm_of_the_other_vendor_are_refused() {
    let lt = library();
    let mat = LibMatrix {
        dtype: 14,
        rows: 16,
        cols: 16,
        ld: 16,
    };
    let takes = |batch, algo: &[u64; 8]| lt.takes(&([2, 0, 111, 111], [mat; 4], batch), algo);
    let good = [7, 8, 9, 0, 0, 0, 0, 0];
    assert_eq!(takes(LibBatch::ONE, &good), Ok(()));
    let split = [0x1042, 0, 0x0200_0000, 0, 0, 0, 0, 0];
    assert_eq!(takes(LibBatch::ONE, &split), Ok(()), "a split-K solution");
    for i in 3..8 {
        let mut more = good;
        more[i] = 1;
        assert_eq!(takes(LibBatch::ONE, &more), Err(WRONG), "word {i}");
    }
    let two = LibBatch {
        count: 2,
        strides: [256; 4],
    };
    assert_eq!(takes(two, &good), Err(VendorError::NOT_SUPPORTED));
    // SAFETY: refused without a call.
    let told = unsafe { lt.batch(std::ptr::null_mut(), 2, 256) };
    assert_eq!(told, Err(VendorError::NOT_SUPPORTED));
}
