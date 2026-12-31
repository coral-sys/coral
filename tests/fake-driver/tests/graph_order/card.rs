//! **The card that this program runs on**: every name of the card stands here and nowhere else in
//! the program, but for `main.rs` and `fake.rs`, of which each card has its own. The model that is
//! served on it is in `model.rs`.
/// The vendor's side of the SIMT backend: a GPU as the session holds it, the GPU itself, and what
/// opens and joins it.
pub use coral_backend_hip::{
    HipBackend as Backend, HipGpu as Gpu, HipOpener as Opener,
    HipPendingGroupJoin as PendingGroupJoin,
};
pub use coral_device_mi210::Mi210Target as Target;

/// The card's target on the recording fake.
#[cfg(coral_fake_driver)]
pub type FakeTarget<D, C> =
    coral_backend_gpu_init::target::on_fake::FakeTarget<coral_device_mi210::Mi210Vendor, D, C>;

/// The kernels that the library declares: the card's own, and on the fake what the test puts in,
/// since no card declares its stand-ins.
#[cfg(coral_fake_driver)]
pub use coral_test_plans::made_up::Kernels;
#[cfg(not(coral_fake_driver))]
pub use coral_device_mi210::Mi210Kernels as Kernels;

/// The files of this card's code objects.
pub const OBJECT: coral_backend_gpu::files::ObjectKind =
    coral_backend_gpu::files::ObjectKind::Hsaco;

/// The launch digest of each kernel, by its entry.
pub const KERNELS: &[(&str, &str)] = coral_kernel_mi210::launch_digests::LAUNCH_DIGESTS;

/// The buffers of a plan that hold no value of the graph: a library's workspace, the parts of an
/// attention in two kernels, and what a gather leaves before its rows are put in order.
pub const SCRATCH: [&str; 6] = [
    "workspace",
    "sum",
    "max",
    "partial",
    "gathered_r0",
    "gathered_r1",
];

/// The list of a sort whose order inside an owner is another at each run, the buffer that names the
/// owner of each of its blocks, and the one that says how many places have an owner: none here.
pub const SORTED: Option<[&str; 3]> = None;

/// What the name of the kernel that writes K and V holds.
pub const KV_WRITE: &[&str] = &["reshape_and_cache"];

/// **Fills the local memory of the work groups with `byte`**, on each of `gpus`, by HIP's numbers,
/// by one launch of `lds_fill` out of the code object that `LOCAL_FILL` names (`local_fill.hip`
/// beside this file). An MI210 hands that memory on to the next launch as it was left, so a kernel
/// that reads it before it writes it follows the byte. It reaches the next launch alone, so the
/// memory check asks for one before each. False where `LOCAL_FILL` is not set: then nothing was
/// filled.
///
/// # Errors
/// An object that is not there, and a call that the runtime refuses.
pub fn fill_local(byte: u8, gpus: &[i32]) -> Result<bool, String> {
    let Some(file) = std::env::var_os("LOCAL_FILL") else {
        return Ok(false);
    };
    let mut x = u32::from_ne_bytes([byte; 4]);
    // SAFETY: the runtime is loaded and open in this process, the signatures are those of its header (hip_runtime_api.h), the object is a whole code object that the
    // module copies, and the one parameter lives until the launch has copied it.
    unsafe {
        let hip = hip::Calls::of_the_open_runtime()?;
        let mut was = 0;
        hip::ok("hipGetDevice", (hip.get_device)(&raw mut was))?;
        let filled = gpus.iter().try_for_each(|gpu| {
            let mut kernel = std::ptr::null_mut();
            let none = std::ptr::null_mut();
            let mut params = [(&raw mut x).cast()];
            hip::ok("hipSetDevice", (hip.set_device)(*gpu))?;
            // Loaded at the first fill and kept until the program ends, as a fill stands before
            // each launch.
            let mut loaded = hip::LOADED
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let module = if let Some(module) = loaded.get(gpu) {
                *module as *mut std::ffi::c_void
            } else {
                let object = std::fs::read(&file)
                    .map_err(|e| format!("LOCAL_FILL {}: {e}", file.display()))?;
                let mut module = std::ptr::null_mut();
                hip::ok(
                    "hipModuleLoadData",
                    (hip.load)(&raw mut module, object.as_ptr().cast()),
                )?;
                loaded.insert(*gpu, module as usize);
                module
            };
            let found = hip::ok(
                "hipModuleGetFunction",
                (hip.function)(&raw mut kernel, module, c"lds_fill".as_ptr()),
            );
            found.and_then(|()| {
                // 1,024 groups of 256: every compute unit gets several.
                let r = (hip.launch)(
                    kernel,
                    1024,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    none,
                    params.as_mut_ptr(),
                    none.cast(),
                );
                hip::ok("hipModuleLaunchKernel", r)?;
                hip::ok("hipDeviceSynchronize", (hip.wait)())
            })
        });
        // The server's own GPU is the current one again, also after an error.
        filled.and(hip::ok("hipSetDevice", (hip.set_device)(was)))?;
    }
    Ok(true)
}

/// The calls of the HIP runtime that [`fill_local`] makes itself: the server has no launch of a
/// kernel that no plan names.
mod hip {
    use std::collections::BTreeMap;
    use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
    use std::sync::Mutex;
    type Handle = *mut c_void;

    /// By GPU, the module of `local_fill.hip` by its handle's number, from the first fill on.
    pub static LOADED: Mutex<BTreeMap<i32, usize>> = Mutex::new(BTreeMap::new());

    unsafe extern "C" {
        fn dlopen(file: *const c_char, flags: c_int) -> Handle;
        fn dlsym(library: Handle, name: *const c_char) -> Handle;
    }

    // The runtime's own signatures (hip_runtime_api.h).
    type GetDevice = unsafe extern "C" fn(*mut c_int) -> c_int;
    type SetDevice = unsafe extern "C" fn(c_int) -> c_int;
    type Load = unsafe extern "C" fn(*mut Handle, *const c_void) -> c_int;
    type Function = unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> c_int;
    /// The kernel, its groups, their threads, the shared bytes, the stream, and the parameters in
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

    pub struct Calls {
        pub get_device: GetDevice,
        pub set_device: SetDevice,
        pub load: Load,
        pub function: Function,
        pub launch: Launch,
        pub wait: Wait,
    }

    impl Calls {
        /// The calls of the runtime that the server has open. It is not loaded here: `RTLD_NOLOAD`
        /// (4) finds it or fails.
        ///
        /// # Safety
        /// The library's functions have the signatures above.
        pub unsafe fn of_the_open_runtime() -> Result<Calls, String> {
            // SAFETY: a name that ends in 0, and flags of dlfcn.h: RTLD_NOW and RTLD_NOLOAD.
            let library = unsafe { dlopen(c"libamdhip64.so.7".as_ptr(), 2 | 4) };
            if library.is_null() {
                return Err("the HIP runtime is not open in this process".to_string());
            }
            let of = |name: &CStr| {
                // SAFETY: a library that is open, and a name that ends in 0.
                let f = unsafe { dlsym(library, name.as_ptr()) };
                if f.is_null() {
                    Err(format!("the HIP runtime has no {name:?}"))
                } else {
                    Ok(f)
                }
            };
            // SAFETY: each is the function of that name, with the signature of its field.
            unsafe {
                use std::mem::transmute as as_fn;
                Ok(Calls {
                    get_device: as_fn::<Handle, GetDevice>(of(c"hipGetDevice")?),
                    set_device: as_fn::<Handle, SetDevice>(of(c"hipSetDevice")?),
                    load: as_fn::<Handle, Load>(of(c"hipModuleLoadData")?),
                    function: as_fn::<Handle, Function>(of(c"hipModuleGetFunction")?),
                    launch: as_fn::<Handle, Launch>(of(c"hipModuleLaunchKernel")?),
                    wait: as_fn::<Handle, Wait>(of(c"hipDeviceSynchronize")?),
                })
            }
        }
    }

    pub fn ok(call: &str, code: c_int) -> Result<(), String> {
        if code == 0 {
            Ok(())
        } else {
            Err(format!("{call} gave {code}"))
        }
    }
}

/// The version of the card's driver, as its kernel module says it, for a run's log. No check rests
/// on it.
pub fn driver() -> String {
    let said = std::fs::read_to_string("/sys/module/amdgpu/version").unwrap_or_default();
    said.split_whitespace()
        .find(|x| x.contains('.') && x.split('.').all(|n| n.parse::<u32>().is_ok()))
        .unwrap_or("not told")
        .into()
}
