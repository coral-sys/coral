//! **One vendor's BLASLt library on one GPU, for cuBLASLt and hipBLASLt alike**: both export the
//! same calls, so one handle ([`LtHandle`]) makes them. Where the two differ, the vendor's crate
//! says how ([`LtLibrary`]): how the library is opened, how it is asked whether it supports an
//! algorithm, whether its layouts carry a batch, and what it does not take.
//!
//! A product runs only with an algorithm that was recorded from the same library and that the
//! library accepted at the start, on exactly the layouts of the product and at every row count of
//! its bucket ([`LtHandle::admit_pick`]). What may be admitted and what a call hands over is
//! decided by the verified [`crate::checks::lt`]. A call that no admission made cannot be said
//! here.
use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::checks::lt::batch_span_bytes;
use crate::{
    call_is_live, handle_on, DeviceBind, DriverRuntime, FfiErr, LibMatmul, LibRun, LibShape,
    LtAdmitted, LtPins, LtTemplate, VendorError,
};

type P = *mut c_void;
type C = *const c_void;

/// Makes a handle: (handle).
pub type LtCreate = unsafe extern "C" fn(*mut P) -> c_int;
/// Ends a handle, a descriptor or a layout: (what ends).
pub type LtDestroy = unsafe extern "C" fn(P) -> c_int;
/// Makes a descriptor: (descriptor, compute type, scale type).
pub type LtDescCreate = unsafe extern "C" fn(*mut P, c_int, c_int) -> c_int;
/// Makes a layout: (layout, type, rows, columns, leading dimension).
pub type LtLayoutCreate = unsafe extern "C" fn(*mut P, c_int, u64, u64, i64) -> c_int;
/// Sets an attribute of a descriptor or a layout: (which, attribute, value, bytes of it).
pub type LtSet = unsafe extern "C" fn(P, c_int, C, usize) -> c_int;
/// Runs a product: (handle, descriptor, alpha, A, layout of A, B, layout of B, beta, C, layout of
/// C, D, layout of D, algorithm, workspace, its bytes, stream).
#[rustfmt::skip]
pub type LtMatmul = unsafe extern "C" fn(P, P, C, C, P, C, P, C, C, P, P, P, C, P, usize, P) -> c_int;

/// **The entry points that both libraries export**, with the signatures of `cublasLt.h` and
/// `hipblaslt.h`.
#[derive(Clone, Copy)]
pub struct LtEntries {
    /// Makes a handle on the calling thread's current device.
    pub create: LtCreate,
    /// Ends a handle.
    pub destroy: LtDestroy,
    /// Runs a product.
    pub matmul: LtMatmul,
    /// Makes a product's descriptor.
    pub desc_create: LtDescCreate,
    /// Sets one of its attributes.
    pub desc_set: LtSet,
    /// Ends it.
    pub desc_destroy: LtDestroy,
    /// Makes a matrix layout.
    pub layout_create: LtLayoutCreate,
    /// Ends it.
    pub layout_destroy: LtDestroy,
}

/// **A question to the library**: does it support `algo` for the product of `desc` on `layouts` (A,
/// B, C and D), with the scalars alpha and beta?
pub struct LtQuestion<'a> {
    /// The handle asked.
    pub handle: P,
    /// The product's descriptor.
    pub desc: P,
    /// The layouts of A, B, C and D.
    pub layouts: [P; 4],
    /// Alpha and beta of the product that will run. cuBLASLt's question has no place for them, so
    /// its answer does not speak of beta.
    pub scalars: (f32, f32),
    /// The algorithm.
    pub algo: &'a [u64; 8],
}

/// **One vendor's library, opened from pinned bytes**, and all that differs between the vendors.
///
/// # Safety
/// [`LtLibrary::entries`] gives the functions that its fields name, of a library that this value
/// keeps loaded, and that library's handles may be used from any thread. [`LtLibrary::batch`] and
/// [`LtLibrary::asks`] call nothing but that library.
pub unsafe trait LtLibrary: Send + Sync {
    /// Its name in a report.
    const NAME: &'static str;
    /// The numbers of the descriptor's attributes for the transposes of A and B.
    const TRANSPOSES: [c_int; 2];
    /// Its entry points.
    fn entries(&self) -> &LtEntries;
    /// The digest of the pinned bytes that it was opened from.
    fn digest(&self) -> [u8; 32];
    /// Refuses to make another handle when the process has changed since the open.
    fn may_make(&self) -> Result<(), FfiErr> {
        Ok(())
    }
    /// Refuses the handle just made, when making it brought in a library from outside the pinned
    /// files.
    fn was_made(&self) -> Result<(), FfiErr> {
        Ok(())
    }
    /// Refuses what this library does not take, before a descriptor is made: a batch, a transpose,
    /// an algorithm of another vendor.
    fn takes(&self, shape: &LibShape, algo: &[u64; 8]) -> Result<(), VendorError>;
    /// Refuses a product that this library may not be handed, though it supports the algorithm.
    fn may_run(&self, _: &LibMatmul) -> Result<(), VendorError> {
        Ok(())
    }
    /// Says on `layout` that it stands for `count` matrices, each `stride` elements after the one
    /// before.
    ///
    /// # Safety
    /// `layout` is live.
    unsafe fn batch(&self, layout: P, count: u64, stride: u64) -> Result<(), VendorError>;
    /// Asks the library `q`: the workspace that the algorithm needs, in bytes, or the refusal.
    ///
    /// # Safety
    /// The handle, the descriptor and the layouts of `q` are live and this library's, and the
    /// handle's device is current.
    unsafe fn asks(&self, q: &LtQuestion<'_>) -> Result<u64, VendorError>;
}

/// **A pick that a handle admitted at the start** (a capability): the library accepted its
/// algorithm on exactly its product's layouts at every row count of its bucket `(lo, hi]`, within
/// the workspace that was recorded for it. Only [`LtHandle::admit_pick`] makes one, and
/// [`LtHandle::matmul_call`] takes the algorithm and the layouts from here alone, so a call that
/// was never checked, or a raw algorithm, cannot be said to it.
///
/// It belongs to the handle that admitted it, by the handle's serial and the digest of its library,
/// and to the index at which that handle pinned it ([`LtPins::pin`]). Neither `Clone` nor `Copy`.
///
/// ```compile_fail,E0451
/// use coral_driver_ffi::{blaslt::LtPick, LtAdmitted};
/// fn forge(pick: LtAdmitted) -> LtPick {
///     LtPick { pick, index: 0, handle: 0, library: [0; 32] }
/// }
/// ```
#[derive(Debug, PartialEq, Eq)]
pub struct LtPick {
    pick: LtAdmitted,
    index: u32,
    handle: u64,
    library: [u8; 32],
}

impl LtPick {
    /// What the library admitted: the product, its row bucket, the algorithm and the workspace that
    /// it reported.
    pub fn admitted(&self) -> &LtAdmitted {
        &self.pick
    }
    /// The index at which its handle pinned it, which a call that runs it must name.
    pub fn index(&self) -> u32 {
        self.index
    }
}

/// The serial of the next handle of this process, of either vendor.
static NEXT_HANDLE: AtomicU64 = AtomicU64::new(1);

/// A product's descriptor and the layouts made for it so far: A, B, C and D once it is whole.
struct Shape {
    desc: P,
    layouts: Vec<P>,
}

/// **A live handle on library `L`, on one GPU.** The descriptor and the layouts of each product
/// shape are made at its first call and end with the handle.
pub struct LtHandle<L: LtLibrary> {
    handle: P,
    serial: u64,
    /// The GPU that the handle was made on, made current before anything of it ends.
    device: DeviceBind,
    shapes: Mutex<HashMap<LibShape, Shape>>,
    /// The picks that it admitted, by index.
    pins: Mutex<LtPins>,
    // Last, so that the library stays loaded until the handle has ended (`Drop`). Every handle on
    // one loaded library shares it.
    library: Arc<L>,
}

// SAFETY: the handles of both libraries may be used from any host thread (`LtLibrary`'s contract), and what is kept beside the handle is behind a lock.
unsafe impl<L: LtLibrary> Send for LtHandle<L> {}
unsafe impl<L: LtLibrary> Sync for LtHandle<L> {}

impl<L: LtLibrary> LtHandle<L> {
    /// **A new handle on `library`, on the GPU of `device`**, which the caller made current on this
    /// thread. It has a serial and picks of its own, so a pick that one handle admitted never runs
    /// on another. Refused as [`LtLibrary::may_make`] and [`LtLibrary::was_made`] refuse.
    pub fn blas_on(library: Arc<L>, device: DeviceBind) -> Result<Self, FfiErr> {
        library.may_make()?;
        let mut handle: P = std::ptr::null_mut();
        // SAFETY: the library's own function, with one writable pointer.
        let made = unsafe { (library.entries().create)(&mut handle) };
        if made != 0 {
            return Err(FfiErr::StreamCreateFailed(made.cast_unsigned()));
        }
        let lt = LtHandle {
            handle,
            serial: NEXT_HANDLE.fetch_add(1, Ordering::Relaxed),
            device,
            shapes: Mutex::new(HashMap::new()),
            pins: Mutex::new(LtPins::new()),
            library,
        };
        lt.library.was_made()?;
        Ok(lt)
    }

    /// Another handle on the same loaded library, on the GPU of `device`, as [`LtHandle::blas_on`]:
    /// a process loads a pinned library once.
    pub fn blas_like(&self, device: DeviceBind) -> Result<Self, FfiErr> {
        Self::blas_on(Arc::clone(&self.library), device)
    }

    /// The digest of the pinned library that it runs.
    pub fn library_digest(&self) -> [u8; 32] {
        self.library.digest()
    }

    fn pins(&self) -> Result<MutexGuard<'_, LtPins>, VendorError> {
        self.pins.lock().map_err(|_| VendorError::INVALID_VALUE)
    }

    /// **Admits a pick at the start**: [`LtTemplate::admit`], which asks the library about `algo`
    /// at every row count of `rows`, `(lo, hi]`, on a descriptor and layouts made for the question
    /// and ended after it. The pick carries the largest workspace that the library reported and the
    /// next index of the handle's pins: a start admits a program's picks in their order, so that is
    /// the pick's index there.
    ///
    /// Refused, admitting nothing: what `LtTemplate::admit` and [`LtLibrary::takes`] refuse, a
    /// workspace above `max_workspace`, and what the library refuses.
    pub fn admit_pick(
        &self,
        template: &LtTemplate,
        rows: (u64, u64),
        algo: &[u64; 8],
        max_workspace: u64,
        rt: &DriverRuntime,
    ) -> Result<LtPick, VendorError> {
        let pick = template.admit(rows, algo, max_workspace, |t: LtTemplate, m, algo| {
            let words = [t.compute, t.scale, t.trans[0], t.trans[1]];
            self.need_of(&(words, t.mats_at(m), t.batch), t.scalars(), &algo, rt)
        })?;
        let index = self.pins()?.pin(&pick)?;
        Ok(LtPick {
            pick,
            index,
            handle: self.serial,
            library: self.library.digest(),
        })
    }

    /// The workspace that `algo` needs for the product of `shape` with `scalars`. The library's
    /// refusal comes first, then the first failure to end what was made for the question.
    fn need_of(
        &self,
        shape: &LibShape,
        scalars: (f32, f32),
        algo: &[u64; 8],
        rt: &DriverRuntime,
    ) -> Result<u64, VendorError> {
        let made = self.made(shape, algo)?;
        let need = self.asked(&made, scalars, algo, rt);
        let ended = self.ends(&made);
        need.and_then(|need| ended.map(|()| need))
    }

    fn asked(
        &self,
        made: &Shape,
        scalars: (f32, f32),
        algo: &[u64; 8],
        rt: &DriverRuntime,
    ) -> Result<u64, VendorError> {
        handle_on(&self.device, rt.device())?;
        rt.bind_device()?;
        let q = LtQuestion {
            handle: self.handle,
            desc: made.desc,
            layouts: made.whole()?,
            scalars,
            algo,
        };
        // SAFETY: the handle, and what `made` holds, are live and this library's; the handle's GPU is current.
        unsafe { self.library.asks(&q) }
    }

    /// **Makes the descriptor and the layouts of `shape`**, for `algo`. Its scalars are `f32`:
    /// [`LtTemplate::admit`] and [`LibMatmul::check`] refuse any other. On a refusal all that was
    /// made is ended, and the refusal is returned.
    fn made(&self, shape: &LibShape, algo: &[u64; 8]) -> Result<Shape, VendorError> {
        let ([compute, scale, ..], ..) = *shape;
        self.library.takes(shape, algo)?;
        let mut desc: P = std::ptr::null_mut();
        // SAFETY: the library's own function, with one writable pointer.
        VendorError::check(unsafe {
            (self.library.entries().desc_create)(&mut desc, compute, scale)
        })?;
        let mut made = Shape {
            desc,
            layouts: Vec::with_capacity(4),
        };
        match self.fills(&mut made, shape) {
            Ok(()) => Ok(made),
            Err(why) => {
                self.ends(&made).ok();
                Err(why)
            }
        }
    }

    /// Sets the transposes on `made`'s descriptor and makes the four layouts. Refused: a type of no
    /// known size, a matrix that does not fit the address space, and what the library refuses.
    fn fills(&self, made: &mut Shape, (words, mats, batch): &LibShape) -> Result<(), VendorError> {
        let wrong = VendorError::INVALID_VALUE;
        let lib = self.library.entries();
        for (id, code) in L::TRANSPOSES.into_iter().zip(&words[2..]) {
            // SAFETY: a live descriptor; the value is a readable `int`, as both headers have it.
            VendorError::check(unsafe {
                (lib.desc_set)(made.desc, id, std::ptr::from_ref(code).cast(), 4)
            })?;
        }
        for (m, &stride) in mats.iter().zip(&batch.strides) {
            batch_span_bytes(m, batch.count, stride).ok_or(wrong)?;
            let ld = i64::try_from(m.ld).map_err(|_| wrong)?;
            let mut layout: P = std::ptr::null_mut();
            // SAFETY: the library's own function, with one writable pointer.
            VendorError::check(unsafe {
                (lib.layout_create)(&mut layout, m.dtype, m.rows, m.cols, ld)
            })?;
            made.layouts.push(layout);
            if batch.count != 1 {
                // SAFETY: the layout was just made.
                unsafe { self.library.batch(layout, batch.count, stride) }?;
            }
        }
        Ok(())
    }

    /// **Runs `pick` at row count `run.m`** on `rt`'s stream: `run` is a verified launch's payload,
    /// its operands raw device addresses. The algorithm, the product and its layouts come from the
    /// pick; the call brings only what varies. With `record`, the nodes that it adds to an open
    /// capture are attested as one library call.
    ///
    /// Refused before the library is called: a pick of another handle; a row count outside the
    /// pick's bucket or less workspace than the library reported ([`LtAdmitted::call`]); a call
    /// that names another index than the pick's, or an index whose pinned algorithm is another
    /// ([`LtPins::check`]); memory that `rt` does not hold ([`call_is_live`]); what
    /// [`LtLibrary::may_run`] refuses; and a runtime of another GPU than the handle's.
    pub fn matmul_call(
        &self,
        record: bool,
        pick: &LtPick,
        run: &LibRun,
        rt: &DriverRuntime,
    ) -> Result<(), VendorError> {
        let wrong = VendorError::INVALID_VALUE;
        if pick.handle != self.serial || pick.library != self.library.digest() {
            return Err(wrong);
        }
        let call = pick.pick.call(run)?;
        self.pins()?.check(run, pick.index, &pick.pick)?;
        call_is_live(&call, rt)?;
        self.library.may_run(&call)?;
        let ws_len = usize::try_from(call.workspace_len).map_err(|_| wrong)?;
        let mut shapes = self.shapes.lock().map_err(|_| wrong)?;
        let shape = match shapes.entry(call.shape()) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(v) => {
                let made = self.made(v.key(), &call.algo)?;
                v.insert(made)
            }
        };
        let [la, lb, lc, ld] = shape.whole()?;
        let desc = shape.desc;
        handle_on(&self.device, rt.device())?;
        // The GPU is current for the call, recorded or not (assumption `std/drivers/ffi`).
        rt.bind_device()?;
        let [a, b, c, d] = call.addrs.map(|at| at as P);
        let (alpha, beta) = call.scalars();
        let product = || {
            // SAFETY: the library's own function; a live handle, descriptor and layouts; two readable `f32`, as the scale type says; 64 readable bytes of algorithm, of which hipBLASLt reads 24;
            // operands and a workspace inside live memory of `rt` (`call_is_live`); a live stream.
            VendorError::check(unsafe {
                (self.library.entries().matmul)(
                    self.handle,
                    desc,
                    (&raw const alpha).cast(),
                    a,
                    la,
                    b,
                    lb,
                    (&raw const beta).cast(),
                    c,
                    lc,
                    d,
                    ld,
                    call.algo.as_ptr().cast(),
                    call.workspace as P,
                    ws_len,
                    rt.raw_stream(),
                )
            })
        };
        if record {
            // SAFETY: `product` calls the pinned library alone, on `rt`'s own stream.
            unsafe { rt.run_lib_call(product) }
        } else {
            // SAFETY: as above.
            unsafe { rt.run_unrecorded_lib_call(product) }
        }
    }

    /// **Ends what `made` holds**: each layout, then the descriptor. Each is ended whatever became
    /// of the one before, and the first failure is returned; one that did not end keeps the GPU
    /// claimed.
    fn ends(&self, made: &Shape) -> Result<(), VendorError> {
        let lib = self.library.entries();
        let mut ended = Ok(());
        for &l in &made.layouts {
            // SAFETY: the library's own function on a live layout, which is ended here alone: `made` is dropped after it.
            ended = ended.and(VendorError::check(
                self.device.ended(unsafe { (lib.layout_destroy)(l) }),
            ));
        }
        // SAFETY: as above, for the descriptor.
        ended.and(VendorError::check(
            self.device.ended(unsafe { (lib.desc_destroy)(made.desc) }),
        ))
    }
}

impl Shape {
    /// The layouts of A, B, C and D.
    fn whole(&self) -> Result<[P; 4], VendorError> {
        <[P; 4]>::try_from(self.layouts.as_slice()).map_err(|_| VendorError::INVALID_VALUE)
    }
}

impl<L: LtLibrary> Drop for LtHandle<L> {
    fn drop(&mut self) {
        // All that ends here ends on the handle's GPU. When that cannot be made current, the handle
        // and what it made are leaked, which is safe, and the GPU stays claimed.
        if let Err(why) = self.device.bind() {
            self.device.keep();
            crate::report(format_args!(
                "coral-ffi: {} teardown skipped, set_device returned {}",
                L::NAME,
                why.code()
            ));
            return;
        }
        let shapes = std::mem::take(
            self.shapes
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner),
        );
        for made in shapes.values() {
            self.ends(made).ok();
        }
        // SAFETY: the library's own function on the live handle, which is ended once, before the library closes.
        self.device
            .ended(unsafe { (self.library.entries().destroy)(self.handle) });
    }
}
