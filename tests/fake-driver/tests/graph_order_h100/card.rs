//! **The card that this program runs on, an H100**: every name of the card stands here and nowhere
//! else in the program. The model that is served on it is in `model.rs`.
/// The vendor's side of the SIMT backend: a GPU as the session holds it, the GPU itself, and what
/// opens and joins it.
pub use coral_backend_cuda::{
    CudaBackend as Backend, CudaGpu as Gpu, CudaOpener as Opener,
    CudaPendingGroupJoin as PendingGroupJoin,
};
pub use coral_device_h100::H100Target as Target;

/// The card's target on the recording fake.
#[cfg(coral_fake_driver)]
pub type FakeTarget<D, C> =
    coral_backend_gpu_init::target::on_fake::FakeTarget<coral_device_h100::H100Vendor, D, C>;

/// The kernels that the library declares: the card's own, and on the fake what the test puts in,
/// since no card declares its stand-ins.
#[cfg(coral_fake_driver)]
pub use coral_test_plans::made_up::Kernels;
#[cfg(not(coral_fake_driver))]
pub use coral_device_h100::H100Kernels as Kernels;

/// The files of this card's code objects.
pub const OBJECT: coral_backend_gpu::files::ObjectKind =
    coral_backend_gpu::files::ObjectKind::Cubin;

/// The launch digest of each kernel, by its entry.
pub const KERNELS: &[(&str, &str)] = coral_kernel_h100::launch_digests::LAUNCH_DIGESTS;

/// The buffers of a plan that hold no value of the graph: a library's workspace, of which
/// DeepSeek's attention has two by names of their own, for the product before it and the one after
/// it; and the sums of attention that nobody reads. What attention's first kernel plans for its
/// second is compared, all four tables (`lengths`, `splits`, `near`, `counter`): where a step makes
/// one schedule for all its layers, a wrong table reaches every layer. That kernel writes the first
/// three for each request that a launch has room for, live or not. The error word counts, as on the
/// MI210.
pub const SCRATCH: [&str; 4] = ["workspace", "keys_space", "values_space", "lse"];

/// The list of a sort whose order inside an owner is another at each run, the buffer that names the
/// owner of each of its blocks, and the one that says how many places have an owner: the entries
/// that each expert works on, for more rows than the experts take without a sort. vLLM's kernel
/// gives an entry its place by an atomic add, and the contract (`folded_sorted_experts`) leaves
/// that order open. The list is compared as its reader takes it: for each expert the same entries,
/// each as often, and what has no owner byte for byte.
pub const SORTED: Option<[&str; 3]> = Some(["order", "block_expert", "padded"]);

/// What the name of a kernel that writes K and V holds, one of these: vLLM's
/// `reshape_and_cache_flash_kernel`, and `concat_and_cache_mla_kernel` for DeepSeek's latents; and
/// our own `coral_ds_latent_in`, which norms a latent and turns it by its position too.
pub const KV_WRITE: &[&str] = &["_and_cache_", "ds_latent_in"];

/// **Fills the memory that a block's threads share with `byte`**, on each of `gpus`, by the
/// driver's numbers, by one launch of `shared_fill` out of the code object that `LOCAL_FILL` names
/// (`local_fill.cu` beside this file). It reaches the next launch alone, so the memory check asks
/// for one before each. NVIDIA does not say that a launch finds what the one before it left there.
/// So the first call for a GPU asks the card: `shared_left` counts, at the next launch, the words
/// that hold it, over all of the memory and over the 8 KB that a small kernel has, and has to find
/// none of the opposite word. That is asked with a word of its own. False where `LOCAL_FILL` is not
/// set, and where the card did not keep every word: then a kernel that reads that memory first is
/// not known to be seen.
///
/// # Errors
/// An object that is not there, a call that the driver refuses, and a count that finds words nobody
/// wrote.
pub fn fill_local(byte: u8, gpus: &[i32]) -> Result<bool, String> {
    let Some(file) = std::env::var_os("LOCAL_FILL") else {
        return Ok(false);
    };
    let object = || std::fs::read(&file).map_err(|e| format!("LOCAL_FILL {}: {e}", file.display()));
    let mut kept = !gpus.is_empty();
    for gpu in gpus {
        // SAFETY: the driver is loaded and open in this process, and the object is a whole code object for this card, which the module copies.
        kept &= unsafe { shared::fill(*gpu, &object, u32::from_ne_bytes([byte; 4])) }?;
    }
    Ok(kept)
}

/// The calls of the CUDA driver that [`fill_local`] makes itself: the server has no launch of a
/// kernel that no plan names.
mod shared {
    use std::collections::BTreeMap;
    use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
    use std::sync::Mutex;
    type Handle = *mut c_void;

    unsafe extern "C" {
        fn dlopen(file: *const c_char, flags: c_int) -> Handle;
        fn dlsym(library: Handle, name: *const c_char) -> Handle;
    }

    /// `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN` and
    /// `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` (cuda.h).
    const MOST_IN_A_BLOCK: c_int = 97;
    const MOST_OF_A_KERNEL: c_int = 8;
    /// Blocks of 256 threads. An H100 has 132 places for blocks that take all of the memory, so
    /// each gets several.
    const BLOCKS: c_uint = 1024;
    const THREADS: c_uint = 256;
    /// What a small kernel has.
    const FEW: c_uint = 8192;
    /// The word by which a GPU is asked whether it keeps a fill.
    const MARK: u32 = 0xa5c3_1e78;

    /// What a kernel of the middle has: at its first launch with some 28 KB or more, but not all of
    /// the memory, an H100 lost some words of the fill, once a program, and at no later one.
    const WARM: c_uint = 32_784;

    /// By GPU, whether the word that `shared_fill` wrote was there at the next launch.
    static KEPT: Mutex<BTreeMap<c_int, bool>> = Mutex::new(BTreeMap::new());
    /// By GPU, the module of `local_fill.cu` by its handle's number: loaded at the first fill and
    /// kept until the program ends, as a fill stands before each launch.
    static LOADED: Mutex<BTreeMap<c_int, usize>> = Mutex::new(BTreeMap::new());

    // The driver's own signatures (cuda.h).
    type Get = unsafe extern "C" fn(*mut c_int, c_int) -> c_int;
    type Attribute = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
    type Retain = unsafe extern "C" fn(*mut Handle, c_int) -> c_int;
    type OfDevice = unsafe extern "C" fn(c_int) -> c_int;
    type OfHandle = unsafe extern "C" fn(Handle) -> c_int;
    type ToHandle = unsafe extern "C" fn(*mut Handle) -> c_int;
    type Load = unsafe extern "C" fn(*mut Handle, *const c_void) -> c_int;
    type Function = unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> c_int;
    type Set = unsafe extern "C" fn(Handle, c_int, c_int) -> c_int;
    /// The kernel, its blocks, their threads, the shared bytes, the stream, and the parameters in
    /// two forms.
    type Launch = unsafe extern "C" fn(
        Handle,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        Handle,
        *mut Handle,
        *mut Handle,
    ) -> c_int;
    type Wait = unsafe extern "C" fn() -> c_int;
    type Allocate = unsafe extern "C" fn(*mut u64, usize) -> c_int;
    type Words = unsafe extern "C" fn(u64, c_uint, usize) -> c_int;
    type Home = unsafe extern "C" fn(*mut c_void, u64, usize) -> c_int;
    type Free = unsafe extern "C" fn(u64) -> c_int;

    fn ok(call: &str, code: c_int) -> Result<(), String> {
        if code == 0 {
            Ok(())
        } else {
            Err(format!("{call} gave {code}"))
        }
    }

    /// The function `name` of the driver that the server has open. It is not loaded here:
    /// `RTLD_NOLOAD` (4) finds it or fails.
    fn driver_function(name: &CStr) -> Result<Handle, String> {
        // SAFETY: a name that ends in 0, and flags of dlfcn.h: RTLD_NOW and RTLD_NOLOAD.
        let library = unsafe { dlopen(c"libcuda.so.1".as_ptr(), 2 | 4) };
        if library.is_null() {
            return Err("the CUDA driver is not open in this process".to_string());
        }
        // SAFETY: a library that is open, and a name that ends in 0.
        let f = unsafe { dlsym(library, name.as_ptr()) };
        if f.is_null() {
            Err(format!("the CUDA driver has no {name:?}"))
        } else {
            Ok(f)
        }
    }

    /// `$name` of the driver, called with `$x`, which have to be of the signature `$as`; its
    /// refusal is an error.
    macro_rules! call {
        ($name:literal as $as:ty, $($x:expr),*) => {{
            let f = std::mem::transmute::<Handle, $as>(driver_function($name)?);
            ok(&$name.to_string_lossy(), f($($x),*))
        }};
    }

    /// Every shared word of `gpu` becomes `x`, and whether the card keeps them, asked at the first
    /// call for it.
    ///
    /// # Safety
    /// The driver is the one that the server has open, and `object` gives a whole code object of
    /// `local_fill.cu`.
    pub unsafe fn fill(
        gpu: c_int,
        object: &dyn Fn() -> Result<Vec<u8>, String>,
        x: u32,
    ) -> Result<bool, String> {
        // SAFETY: each signature is that of cuda.h, each out pointer lives through its call, and the context is the one that the server's own runtime holds for this GPU.
        unsafe {
            let (mut device, mut context) = (0, std::ptr::null_mut());
            call!(c"cuDeviceGet" as Get, &raw mut device, gpu)?;
            call!(
                c"cuDevicePrimaryCtxRetain" as Retain,
                &raw mut context,
                device
            )?;
            let pushed = call!(c"cuCtxPushCurrent_v2" as OfHandle, context);
            let done = pushed.and_then(|()| {
                let done = with_module(gpu, device, object, x);
                // The server's own context is the current one again, also after an error.
                let mut was = std::ptr::null_mut();
                let popped = call!(c"cuCtxPopCurrent_v2" as ToHandle, &raw mut was);
                done.and_then(|kept| popped.map(|()| kept))
            });
            let released = call!(c"cuDevicePrimaryCtxRelease_v2" as OfDevice, device);
            done.and_then(|kept| released.map(|()| kept))
        }
    }

    /// The same, in the GPU's context.
    unsafe fn with_module(
        gpu: c_int,
        device: c_int,
        object: &dyn Fn() -> Result<Vec<u8>, String>,
        x: u32,
    ) -> Result<bool, String> {
        // SAFETY: as in `fill`.
        unsafe {
            let mut most = 0;
            call!(
                c"cuDeviceGetAttribute" as Attribute,
                &raw mut most,
                MOST_IN_A_BLOCK,
                device
            )?;
            let most = c_uint::try_from(most)
                .ok()
                .filter(|n| *n >= WARM)
                .ok_or("no size of a block's shared memory")?;
            let known = LOADED
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&gpu)
                .copied();
            let module = match known {
                Some(module) => module as Handle,
                None => {
                    let (object, mut module) = (object()?, std::ptr::null_mut());
                    call!(
                        c"cuModuleLoadData" as Load,
                        &raw mut module,
                        object.as_ptr().cast()
                    )?;
                    LOADED
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .insert(gpu, module as usize);
                    module
                }
            };
            filled(gpu, module, most, x)
        }
    }

    unsafe fn filled(gpu: c_int, module: Handle, most: c_uint, x: u32) -> Result<bool, String> {
        // SAFETY: as in `fill`.
        unsafe {
            let known = KEPT
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&gpu)
                .copied();
            let kept = match known {
                Some(kept) => kept,
                None => asked(gpu, module, most)?,
            };
            // After the question, so that the unit's first launch is the next one after it at every
            // call.
            launch(module, c"shared_fill", most, x, None)?;
            Ok(kept)
        }
    }

    /// **Whether this GPU keeps a fill until the next launch**: with a word of its own, which is no
    /// fill of the check and no word that a cleared memory holds.
    unsafe fn asked(gpu: c_int, module: Handle, most: c_uint) -> Result<bool, String> {
        // SAFETY: as in `fill`.
        unsafe {
            let mut left = vec![];
            // The first count is thrown away: whatever the card loses once, at the first launch of
            // a middle size, is lost here and before no unit.
            for (bytes, word) in [(WARM, MARK), (most, MARK), (FEW, MARK), (most, !MARK)] {
                launch(module, c"shared_fill", most, MARK, None)?;
                let mut found = 0u64;
                call!(c"cuMemAlloc_v2" as Allocate, &raw mut found, 4)?;
                let n = counted(module, bytes, word, found);
                let freed = call!(c"cuMemFree_v2" as Free, found);
                left.push(n.and_then(|n| freed.map(|()| n))?);
            }
            let whole = |bytes: c_uint| bytes / 4 * BLOCKS;
            let warm = left.remove(0);
            crate::say(&format!(
                "LOCAL WARM: GPU {gpu}: the first launch with {WARM} bytes a block found {warm} of {} words of the fill, and is thrown away",
                whole(WARM)
            ));
            crate::say(&format!(
                "LOCAL: GPU {gpu}: at the launch behind the fill {} of {} words held it with {most} bytes a block, {} of {} with {FEW}, and {} the opposite",
                left[0], whole(most), left[1], whole(FEW), left[2]
            ));
            if left[2] != 0 {
                return Err(format!(
                    "LOCAL_FILL: {} words hold what nobody wrote: the count is not to be trusted",
                    left[2]
                ));
            }
            let kept = left[0] == whole(most) && left[1] == whole(FEW);
            KEPT.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(gpu, kept);
            Ok(kept)
        }
    }

    /// How many shared words hold `word` when `shared_left` starts with `bytes` a block; `found` is
    /// a word of the GPU.
    unsafe fn counted(module: Handle, bytes: c_uint, word: u32, found: u64) -> Result<u32, String> {
        // SAFETY: as in `fill`; `n` has the four bytes that come home.
        unsafe {
            let mut n = 0u32;
            call!(c"cuMemsetD32_v2" as Words, found, 0, 1)?;
            launch(module, c"shared_left", bytes, word, Some(found))?;
            call!(c"cuMemcpyDtoH_v2" as Home, (&raw mut n).cast(), found, 4)?;
            Ok(n)
        }
    }

    /// One launch of `name` with `bytes` of shared memory a block, and the wait for it.
    unsafe fn launch(
        module: Handle,
        name: &CStr,
        bytes: c_uint,
        x: u32,
        found: Option<u64>,
    ) -> Result<(), String> {
        // SAFETY: as in `fill`; the parameters are those of local_fill.cu and live until the launch has copied them.
        unsafe {
            let mut kernel = std::ptr::null_mut();
            call!(
                c"cuModuleGetFunction" as Function,
                &raw mut kernel,
                module,
                name.as_ptr()
            )?;
            let size = c_int::try_from(bytes).map_err(|e| e.to_string())?;
            call!(c"cuFuncSetAttribute" as Set, kernel, MOST_OF_A_KERNEL, size)?;
            let (mut x, mut words, mut to) = (x, bytes / 4, found.unwrap_or_default());
            let mut params: [Handle; 3] = [
                (&raw mut x).cast(),
                (&raw mut words).cast(),
                (&raw mut to).cast(),
            ];
            let none = std::ptr::null_mut();
            let params = params.as_mut_ptr();
            call!(
                c"cuLaunchKernel" as Launch,
                kernel,
                BLOCKS,
                1,
                1,
                THREADS,
                1,
                1,
                bytes,
                none,
                params,
                none.cast()
            )?;
            call!(c"cuCtxSynchronize" as Wait,)
        }
    }
}

/// The version of the card's driver, as its kernel module says it, for a run's log. No check rests
/// on it.
pub fn driver() -> String {
    let said = std::fs::read_to_string("/proc/driver/nvidia/version").unwrap_or_default();
    said.split_whitespace()
        .find(|x| x.contains('.') && x.split('.').all(|n| n.parse::<u32>().is_ok()))
        .unwrap_or("not told")
        .into()
}
