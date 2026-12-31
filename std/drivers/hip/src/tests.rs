use super::*;
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};

#[test]
fn hip_kernel_node_params_layout() {
    assert_eq!(align_of::<HipKernelNodeParams>(), align_of::<*mut c_void>());
    assert_eq!(offset_of!(HipKernelNodeParams, block_dim), 0);
    assert_eq!(offset_of!(HipKernelNodeParams, extra), 16);
    assert_eq!(offset_of!(HipKernelNodeParams, func), 24);
    assert_eq!(offset_of!(HipKernelNodeParams, grid_dim), 32);
    assert_eq!(offset_of!(HipKernelNodeParams, kernel_params), 48);
    assert_eq!(offset_of!(HipKernelNodeParams, shared_mem_bytes), 56);
    assert!(size_of::<HipKernelNodeParams>() >= 64);
}

/// Pins the layout of `hipDeviceProp_tR0600`, which `hipGetDevicePropertiesR0600` fills (ROCm 6.0
/// to 7.2, x86-64 Linux, computed with `offsetof` from hip_runtime_api.h). A change here must be
/// derived from the headers again.
#[test]
fn device_prop_r0600_layout() {
    assert_eq!(DEVICE_PROP_R0600_SIZE, 1472);
    assert_eq!(DEVICE_PROP_R0600_GCN_ARCH_NAME_OFFSET, 1160);
    assert_eq!(DEVICE_PROP_R0600_GCN_ARCH_NAME_LEN, 256);
    assert_eq!(
        DEVICE_PROP_R0600_NAME,
        (0, 256),
        "name is the struct's first field, char[256]"
    );
    assert_eq!(DEVICE_PROP_R0600_SIZE % 8, 0);
    const {
        assert!(
            DEVICE_PROP_R0600_GCN_ARCH_NAME_OFFSET + DEVICE_PROP_R0600_GCN_ARCH_NAME_LEN
                <= DEVICE_PROP_R0600_SIZE
        )
    };
}

/// A pinned hipBLASLt open refuses any environment variable of hipBLASLt and the libraries it loads
/// (negative controls: the library-path variable, variables that select a solution, and a made-up
/// name with a known prefix); unrelated variables pass.
#[test]
fn a_library_environment_variable_refuses_the_pinned_open() {
    use crate::closure::name_refused;
    for bad in [
        "HIPBLASLT_TENSILE_LIBPATH",
        "TENSILE_SOLUTION_INDEX",
        "GRIDBASED_TOPSOLS",
        "ANALYTICAL_GEMM_PICK",
        "HIPBLASLT_SOME_FUTURE_PATH",
        "ROCBLASLT_X",
        "ROCROLLER_ASSEMBLER",
        "ORIGAMI_LOG_FILE",
    ] {
        assert!(name_refused(bad), "{bad} refused");
    }
    for fine in [
        "PATH",
        "HOME",
        "HIP_VISIBLE_DEVICES",
        "XTENSILE_A",
        "LD_BIND_NOW",
    ] {
        assert!(!name_refused(fine), "{fine} passes");
    }
}

/// **A closure open refuses every variable that changes how the ROCm libraries work** (controls:
/// for each prefix a name that the pinned files read, and made-up names with a known prefix). The
/// names that only choose the visible GPUs, `HIP_PATH` and unrelated ones pass.
#[test]
fn a_runtime_variable_is_refused_by_its_prefix() {
    use crate::closure::{name_refused, RUNTIME_ENV_PREFIXES};
    let bad = [
        "DEBUG_HIP_GRAPH_CLASSIC_PATH",
        "DEBUG_CLR_MAX_BATCH_SIZE",
        "DEBUG_GPU_FLAGS",
        "AMD_GPU_FORCE_SINGLE_FP_DENORM",
        "HIP_LAUNCH_BLOCKING",
        "HIPRTC_COMPILE_OPTIONS_APPEND",
        "HSA_OVERRIDE_GFX_VERSION",
        "GPU_MAX_HW_QUEUES",
        "ROC_GLOBAL_CU_MASK",
        "PAL_DISABLE_SDMA",
        "OCL_SET_SVM_SIZE",
        "OPENCL_USE_NC_MEMORY_POLICY",
        "CL_KHR_FP64",
        "LOADER_OPTIONS_APPEND",
        "RSMI_DEBUG_ENUM_OVERRIDE",
        "CPU_MEMORY_GUARD_PAGES",
        "PARAMETERS_MIN_ALIGNMENT",
        "MEMOBJ_BASE_ADDR_ALIGN",
        "REMOTE_ALLOC",
        "DISABLE_DEFERRED_ALLOC",
        "PM4_TARGET_XCC",
        "CLANG_CONFIG_PATH",
        "LLVM_OVERRIDE_PRODUCER",
        "LLD_VERSION",
        "NCC_C_INCLUDE_PATH",
        "XCC_C_INCLUDE_PATH",
        "CPATH",
        "C_INCLUDE_PATH",
        "CPLUS_INCLUDE_PATH",
        "COMPILER_PATH",
        "LIBRARY_PATH",
        "ROCP_TOOL_LIBRARIES",
        "ROCPROFILER_REGISTER_LIBRARY",
        "OMP_TOOL_LIBRARIES",
        "INTEL_LIBITTNOTIFY64",
        "NVTX_INJECTION64_PATH",
    ];
    for p in RUNTIME_ENV_PREFIXES {
        assert!(
            bad.iter().any(|b| b.starts_with(p)),
            "no control has the prefix {p}"
        );
    }
    for b in bad {
        assert!(name_refused(b), "{b} refused");
    }
    // More names with a prefix above, some of them made up.
    for b in [
        "HSA_TOOLS_LIB",
        "AMD_COMGR_CACHE",
        "AMD_COMGR_CACHE_DIR",
        "AMD_COMGR_DRIVER_OPTIONS_APPEND",
        "HSA_XNACK",
        "HSA_ENABLE_SDMA",
        "ROCPROFILER_REGISTER_FORCE_LOAD",
        "ROCP_TOOL_ATTACH",
        "DEBUG_HIP_SOME_FUTURE_PATH",
        "HIP_PATH_X",
    ] {
        assert!(name_refused(b), "{b} refused");
    }
    for fine in [
        "PATH",
        "ROCM_PATH",
        "HIP_PATH",
        "HIP_VISIBLE_DEVICES",
        "GPU_DEVICE_ORDINAL",
        "ROCR_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "OMP_NUM_THREADS",
        "XROCP_A",
        "MY_HSA_TOOLS_LIB",
        "LD_LIBRARY_PATH",
    ] {
        assert!(!name_refused(fine), "{fine} passes");
    }
}

/// The names that a file trace showed ROCm looking for, written out here: the code's own lists must
/// hold them.
const HSA_NAMES: [&str; 2] = ["libhsa-amd-aqlprofile64.so.1", "libhsa-amd-aqlprofile64.so"];
const RCCL_NAMES: [&str; 3] = [
    "libhsa-runtime64.so",
    "libnccl-net.so",
    "librccl-profiler.so",
];

/// A folder of this test, with a loader cache file in it whose content is `text`.
fn machine(test: &str, text: &str) -> (std::path::PathBuf, String) {
    let dir = std::env::temp_dir().join(format!("coral-{test}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a folder");
    let cache = dir.join("cache");
    std::fs::write(&cache, text).expect("the cache");
    (dir, cache.to_string_lossy().into_owned())
}

/// **Each opening looks for its own names before it loads anything**: the closure's for HSA's two,
/// RCCL's for its three. The bytes given are no library, so an opening that did not look would fail
/// with another error.
#[test]
fn an_opening_looks_before_it_loads() {
    use coral_driver_ffi::LoaderPlaces;
    use crate::RocmClosure;
    let code = b"no library";
    let pin = coral_tcb::digest::sha256(code);
    let refused = |e: Option<FfiErr>, n: &str| {
        let why = e.expect("refused").to_string();
        assert!(
            why.contains(&format!("would find and load /opt/{n},")),
            "{n}: {why}"
        );
    };
    for n in HSA_NAMES {
        let (dir, cache) = machine(&format!("look-{n}"), &format!("/opt/{n}\0"));
        let at = LoaderPlaces {
            cache: &cache,
            dirs: &[],
        };
        refused(
            RocmClosure::require_where(&[("libamdhip64.so.7", code, pin)], &at).err(),
            n,
        );
        std::fs::remove_dir_all(&dir).expect("the folder goes");
    }
    for n in RCCL_NAMES {
        let (dir, cache) = machine(&format!("look-{n}"), &format!("/opt/{n}\0"));
        let at = LoaderPlaces {
            cache: &cache,
            dirs: &[],
        };
        refused(
            crate::rccl::require_where(code, &pin, &[crate::rccl::IB_DISABLE], &at).err(),
            n,
        );
        std::fs::remove_dir_all(&dir).expect("the folder goes");
    }
}

/// The algorithm check's workspace fails closed. A written requirement is reported. A success that
/// leaves the output unwritten reports `usize::MAX`, above every bound, so the bound check at
/// admission refuses the pick. "Not supported" (`HIPBLAS_STATUS_INVALID_VALUE`, 3) and any other
/// status but success refuse, with no fallback.
#[test]
fn the_algorithm_check_fails_closed() {
    use crate::hipblaslt::HipblasLt;
    // SAFETY (each closure): `w` is the one live output word `workspace_need` passes.
    assert_eq!(
        HipblasLt::workspace_need(|w| unsafe {
            *w = 4096;
            0
        })
        .ok(),
        Some(4096),
        "a written requirement"
    );
    let unwritten = HipblasLt::workspace_need(|_| 0).expect("success");
    assert!(
        unwritten >= 32 << 20 && unwritten == usize::MAX as u64,
        "unwritten: above every bound ({unwritten})"
    );
    for status in [3, 7, 11] {
        assert!(
            HipblasLt::workspace_need(|w| unsafe {
                *w = 0;
                status
            })
            .is_err(),
            "status {status} refuses"
        );
    }
}

/// **Only a tree whose every file matches its pin is opened**: a file of another digest is refused
/// before the tree is built, and the refusal names both digests (negative control).
#[test]
fn only_pinned_tree_files_are_opened() {
    use crate::hipblaslt::HipblasLt;
    use coral_driver_ffi::{FfiErr};
    use coral_tcb::digest::sha256;
    let (so, kernels) = (
        b"not a shared library".as_slice(),
        b"not a kernel object".as_slice(),
    );
    let other = sha256(b"the pinned kernel object");
    let files = [
        ("libhipblaslt.so.1", so, sha256(so)),
        ("hipblaslt/library/k.co", kernels, other),
    ];
    match HipblasLt::require_pinned(&files, "libhipblaslt.so.1") {
        Err(FfiErr::PinMismatch { expected, got }) => {
            assert_eq!((expected, got), (other, sha256(kernels)))
        }
        Err(e) => panic!("refused for another reason: {e}"),
        Ok(_) => panic!("a file of another digest opened"),
    }
}

/// **The HIP symbol loader, run on the CPU** against a stub library that exports every name that
/// this crate's source resolves (`stub_library` of `coral-ffi-fakes`). A refused or missing symbol
/// fails here in seconds, not only when the real vendor library is opened on a GPU machine.
mod stub_load {
    use crate::resolve;
    use coral_ffi_fakes::stub_library::{bound_symbols, get_each, stub_library};
    use coral_driver_ffi::{FfiErr, LoadedLibrary};
    use std::path::Path;

    /// Every name that this crate's non-test source passes to `get` (the runtime table, hipBLASLt
    /// and uncached allocation).
    fn bound() -> Vec<String> {
        let names =
            bound_symbols(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src")).expect("read src");
        for known in [
            "hipStreamCreateWithFlags",
            "hipModuleLaunchKernel",
            "hipGraphInstantiate",
        ] {
            assert!(
                names.iter().any(|n| n == known),
                "the scan missed {known}: {names:?}"
            );
        }
        names
    }

    fn stub(names: &[String]) -> LoadedLibrary {
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        stub_library(&refs).expect("build the stub library")
    }

    /// The full load: every bound name passes the loader's filter, and [`resolve`] finds its whole
    /// table. A name that the scan missed is absent from the stub, so it fails this load too.
    #[test]
    fn every_bound_symbol_loads_from_a_stub_library() {
        let names = bound();
        let lib = stub(&names);
        get_each(&lib, &names).expect("every bound name passes the loader's filter");
        match resolve(&lib) {
            // `hipHostMallocNumaUser`, as the header has it: pinned host memory follows the memory
            // policy.
            Ok((sym, ..)) => {
                assert_eq!(sym.host_alloc_policy_flag, 0x2000_0000);
                // HIP has no query of a kernel's parameters, so the table has the reader of code
                // objects.
                assert!(sym.func_get_param_info.is_none());
                let read = sym.param_sizes_in.expect("the reader of code objects");
                assert_eq!(read(b"no code object", b"k"), None);
            }
            Err(e) => panic!("the HIP loader failed on a stub exporting every bound name: {e}"),
        }
    }

    /// Negative control: a table that also names an entry point that `CAPTURE_BRANCHING` refuses (a
    /// value wait) fails with `SymbolRefused` at that name, though the stub exports it.
    #[test]
    fn a_bound_capture_branching_symbol_is_refused() {
        let refused = "hipStreamWaitValue32";
        let mut names = bound();
        names.push(refused.into());
        let lib = stub(&names);
        match get_each(&lib, &names) {
            Err(FfiErr::SymbolRefused(s)) => assert_eq!(s, refused),
            r => panic!("expected SymbolRefused({refused}), got {r:?}"),
        }
    }

    /// Negative control: a stub without one bound symbol (tried for the first and the last entry
    /// point resolved and for the one that takes edges out of a graph) fails the load with
    /// `SymbolMissing`, which names it.
    #[test]
    fn a_stub_missing_one_bound_symbol_fails_the_load() {
        for missing in [
            "hipStreamCreateWithFlags",
            "hipGraphRemoveDependencies",
            "hipGraphInstantiate",
        ] {
            let names: Vec<String> = bound().into_iter().filter(|n| n != missing).collect();
            let lib = stub(&names);
            match resolve(&lib) {
                Err(FfiErr::SymbolMissing { symbol, .. }) => assert_eq!(symbol, missing),
                Err(e) => panic!("without {missing}: expected SymbolMissing, got {e}"),
                Ok(_) => panic!("the HIP loader succeeded without {missing}"),
            }
        }
    }
}

/// **RCCL's look fails closed**: with no closure open in this process it is refused, by a name of
/// its own. `tests/later_loads.rs` runs it over a closure that is open, on libraries that are
/// really loaded.
#[test]
fn rccls_look_without_an_open_closure_is_refused() {
    let r = (crate::rccl::RCCL.look)();
    assert!(
        matches!(&r, Err(FfiErr::ClosureOutside(w)) if w.contains("no pinned ROCm closure is open")),
        "{r:?}"
    );
}
