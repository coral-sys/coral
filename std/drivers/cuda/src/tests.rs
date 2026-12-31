use super::*;
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};

#[test]
fn cuda_kernel_node_params_layout() {
    assert_eq!(
        align_of::<CudaKernelNodeParams>(),
        align_of::<*mut c_void>()
    );
    assert_eq!(offset_of!(CudaKernelNodeParams, func), 0);
    assert_eq!(offset_of!(CudaKernelNodeParams, grid_dim), 8);
    assert_eq!(offset_of!(CudaKernelNodeParams, block_dim), 20);
    assert_eq!(offset_of!(CudaKernelNodeParams, shared_mem_bytes), 32);
    assert_eq!(offset_of!(CudaKernelNodeParams, kernel_params), 40);
    assert_eq!(offset_of!(CudaKernelNodeParams, extra), 48);
    assert_eq!(offset_of!(CudaKernelNodeParams, kern), 56);
    assert_eq!(offset_of!(CudaKernelNodeParams, ctx), 64);
    assert!(size_of::<CudaKernelNodeParams>() >= 80);
}

/// **The CUDA symbol loader, run on the CPU** against a stub library that exports every name the
/// crate's source resolves (`coral-ffi-fakes`' `stub_library`). So a refused or missing symbol
/// fails here in seconds, not only when a GPU machine opens the vendor's libraries.
mod stub_load {
    use crate::resolve;
    use coral_ffi_fakes::stub_library::{bound_symbols, get_args, get_each, stub_library};
    use coral_driver_ffi::{FfiErr, LoadedLibrary};
    use std::path::Path;

    /// Every name that this crate's non-test source passes to `get`: the runtime's, the driver's,
    /// cuBLASLt's and the tensor map encoder's.
    fn bound() -> Vec<String> {
        let names =
            bound_symbols(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src")).expect("read src");
        for known in [
            "cudaStreamCreateWithFlags",
            "cuLaunchKernel",
            "cudaGraphInstantiate",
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

    /// The full load: every bound name passes the loader's filter, and `LiveCudaFfi` resolves its
    /// whole table (runtime and driver both opened from the stub). A name that the scan missed is
    /// not in the stub, so it fails this load too.
    #[test]
    fn every_bound_symbol_loads_from_a_stub_library() {
        let names = bound();
        let lib = stub(&names);
        get_each(&lib, &names).expect("every bound name passes the loader's filter");
        if let Err(e) = resolve(&lib, &lib) {
            panic!("the CUDA loader failed on a stub exporting every bound name: {e}");
        }
    }

    /// **The driver's one call for many copies is bound by no name**, also from a driver that has
    /// it. On an H100 with driver 580.196.07 (29 December 2026) the call by itself, from a Python
    /// script without a kernel or a graph and at most 1,280 pieces a call: 900 pieces of 8,192 and
    /// 24,576 bytes by turns, 5 pieces wrong and NO error; 1,280 of 4,096 and 12,288, 4 wrong and
    /// no error; 600, 1,280 and 1,546 of 8,192 and 24,576, the card stopped in the first round
    /// (error 719, Xid 32); 1,280 of 8,192 and 16,384, the process ended by a segmentation fault.
    /// Other lists lived for some seconds each. A size or a number under which it is safe is not
    /// known.
    #[test]
    fn the_call_for_many_copies_is_not_bound() {
        let batch = [
            "cuMemcpyBatchAsync",
            "cuMemcpyBatchAsync_v2",
            "cuGetProcAddress",
            "cuGetProcAddress_v2",
        ];
        let mut names = bound();
        for n in batch {
            assert!(names.iter().all(|m| m != n), "{n} is bound");
            names.push(n.into());
        }
        let lib = stub(&names);
        let sym = resolve(&lib, &lib).map(|(sym, _)| sym);
        assert!(sym.is_ok_and(|sym| sym.memcpy_batch.is_none()));
        for file in ["lib.rs", "closure.rs", "driver.rs"] {
            let text = std::fs::read_to_string(
                Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join(file),
            )
            .expect("a file of src");
            let code = text.lines().filter(|l| !l.trim_start().starts_with("//"));
            assert_eq!(
                code.filter(|l| l.contains("MemcpyBatch")).count(),
                0,
                "{file} names the call in its code"
            );
        }
    }

    /// **A driver that lacks one of the eight calls for mapped memory opens as any other**, and
    /// offers none of them. Control: with all of them it offers them.
    #[test]
    fn a_driver_without_mapped_memory_opens_and_offers_none() {
        let all = bound();
        let offers = |names: &[String]| {
            let lib = stub(names);
            resolve(&lib, &lib)
                .map(|(sym, _)| sym.mapping.is_some())
                .map_err(|e| e.to_string())
        };
        assert_eq!(offers(&all), Ok(true), "control");
        let calls = [
            "GetAllocationGranularity",
            "AddressReserve",
            "AddressFree",
            "Create",
            "Release",
            "Map",
            "SetAccess",
            "Unmap",
        ];
        for missing in calls.map(|c| format!("cuMem{c}")) {
            let names: Vec<String> = all.iter().filter(|n| **n != missing).cloned().collect();
            assert_eq!(names.len() + 1, all.len(), "{missing} is bound");
            assert_eq!(offers(&names), Ok(false), "{missing}");
        }
    }

    /// Negative control: a table that also names an entry point that `CAPTURE_BRANCHING` refuses (a
    /// wait on a value) fails with `SymbolRefused` at that name, though the stub exports it.
    #[test]
    fn a_bound_capture_branching_symbol_is_refused() {
        let refused = "cuStreamWaitValue32";
        let mut names = bound();
        names.push(refused.into());
        let lib = stub(&names);
        match get_each(&lib, &names) {
            Err(FfiErr::SymbolRefused(s)) => assert_eq!(s, refused),
            r => panic!("expected SymbolRefused({refused}), got {r:?}"),
        }
    }

    /// Negative control: a stub that lacks one bound symbol (tried with one of the runtime, one of
    /// the driver and the last one resolved) fails the load with `SymbolMissing`, which names it.
    #[test]
    fn a_stub_missing_one_bound_symbol_fails_the_load() {
        for missing in [
            "cudaStreamCreateWithFlags",
            "cuLaunchKernel",
            "cudaGraphInstantiate",
        ] {
            let names: Vec<String> = bound().into_iter().filter(|n| n != missing).collect();
            let lib = stub(&names);
            match resolve(&lib, &lib) {
                Err(FfiErr::SymbolMissing { symbol, .. }) => assert_eq!(symbol, missing),
                Err(e) => panic!("without {missing}: expected SymbolMissing, got {e}"),
                Ok(_) => panic!("the CUDA loader succeeded without {missing}"),
            }
        }
    }

    /// The scan reads a literal argument, a literal after a turbofish whose type holds a string
    /// (`extern "C"`), a `const NAME: &str` argument and an indexed `const` name table (as NCCL's
    /// `SYMBOLS[i]`). It skips other `get` calls, lower-case identifiers and method names that only
    /// start with `get`.
    #[test]
    fn the_scan_reads_each_argument_form() {
        let text = r#"
            const SYM: &str = "mangled_Z3sym";
            const TABLE: [&str; 2] = ["tableA", "tableB"];
            let a = lib.get("plainName")?;
            let b = lib.get::<unsafe extern "C" fn(*mut P) -> c_int>("turbofishName")?;
            let c = lib.get(SYM)?;
            let t = (lib.get::<CommAbort>(TABLE[1])?, lib2.get("sameLine")?);
            let d = map.get(i).map(|x| f("notASymbol"));
            let e = v.get_mut("alsoNot");
            let g = lib.get(lower_case)?;
        "#;
        assert_eq!(
            get_args(text),
            [
                "plainName",
                "turbofishName",
                "mangled_Z3sym",
                "tableA",
                "tableB",
                "sameLine"
            ]
        );
    }
}

/// **NCCL's list of variables, and a second NCCL** ([`crate::nccl`]). Its opening against a closure
/// is tested in tests/opening.rs.
mod nccl_loads {
    use crate::nccl::env::{nccl_environment, CAPTURED, IB_DISABLE, NO_CONF, NO_PLUGINS, TUNER};
    use crate::nccl::second_nccl;
    use coral_driver_ffi::{FfiErr, PinnedBytes, PinnedTree};

    /// A list that NCCL opens with, without a tuner.
    fn list() -> Vec<(&'static str, &'static str)> {
        [IB_DISABLE, NO_CONF]
            .into_iter()
            .chain(NO_PLUGINS)
            .chain(CAPTURED)
            .chain([(TUNER, "none")])
            .collect()
    }

    /// Each line that NCCL must be opened with, taken out or given another value, has the list
    /// refused by its name.
    #[test]
    fn a_list_without_one_of_its_lines_is_refused() {
        assert!(nccl_environment(&list()).is_ok());
        for (i, (name, value)) in list().into_iter().enumerate() {
            let mut without = list();
            without.remove(i);
            let mut other = list();
            other[i].1 = if value == "1" {
                "0"
            } else {
                "/usr/lib64/libx.so"
            };
            for bad in [without, other] {
                assert!(
                    matches!(nccl_environment(&bad), Err(FfiErr::EnvRefused(w)) if w.contains(name)),
                    "{bad:?}"
                );
            }
        }
    }

    /// **A second entry of a name does not hide behind the first**, which may be the one that is
    /// checked while the second is the one that is set. Nor does a name pass that is not NCCL's: it
    /// would be set and nothing would check it.
    #[test]
    fn a_name_twice_or_none_of_nccls_is_refused() {
        for (name, value) in [
            IB_DISABLE,
            (NO_CONF.0, "/tmp/x"),
            (TUNER, "/usr/lib64/libx.so"),
            (TUNER, "none"),
        ] {
            let bad = [list(), vec![(name, value)]].concat();
            assert!(
                matches!(nccl_environment(&bad), Err(FfiErr::EnvRefused(w)) if w == format!("{name:?} cannot be on the list: Twice"))
            );
        }
        for name in ["LD_PRELOAD", "CUDA_LAUNCH_BLOCKING", "RCCL_MSCCL_ENABLE"] {
            let bad = [list(), vec![(name, "1")]].concat();
            assert!(
                matches!(nccl_environment(&bad), Err(FfiErr::EnvRefused(w)) if w == format!("{name:?} cannot be on the list: NotWatched"))
            );
        }
        let more = [
            list(),
            vec![("NCCL_ALGO", "ring"), ("CORAL_COLL_BANDS", "world=2;")],
        ]
        .concat();
        assert!(
            nccl_environment(&more).is_ok(),
            "control: more of NCCL's own names"
        );
    }

    /// The tuner is the path of a sealed pinned file. The path of another file that exists is
    /// refused.
    #[test]
    fn a_tuner_is_a_sealed_pinned_file() {
        let code = b"a tuner";
        let checked = PinnedBytes::check(code, &coral_tcb::digest::sha256(code)).expect("its pin");
        let env = coral_driver_ffi::LoaderEnv::default();
        let tree = PinnedTree::build_with_env(&[("tuner.so", &checked)], &env).expect("sealed");
        let path = tree.fd_path("tuner.so").expect("its path");
        let mut with = list();
        with.pop();
        with.push((TUNER, &path));
        assert!(nccl_environment(&with).is_ok());
        with.pop();
        with.push((TUNER, "/proc/self/exe"));
        assert!(nccl_environment(&with).is_err());
    }

    #[test]
    fn a_second_nccl_is_caught() {
        let strings = |v: &[&str]| v.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let ours = strings(&["/proc/self/fd/7", "/usr/lib/x86_64-linux-gnu/libc.so.6"]);
        assert_eq!(second_nccl(&ours), None);
        for other in [
            "/opt/nccl/lib/libnccl.so.2",
            "/opt/nccl/lib/libnccl.so",
            "/opt/nccl/lib/libnccl.so.2.21.5",
        ] {
            let two = strings(&["/proc/self/fd/7", other]);
            assert_eq!(second_nccl(&two).as_deref(), Some(other), "{other}");
        }
        assert_eq!(
            second_nccl(&strings(&["/usr/lib/libnccl-net.so"])),
            None,
            "another library, not a NCCL copy"
        );
    }
}

/// A GPU is refused that reports more processors, or more shared memory in each, than the kernels'
/// contracts allow for, or that reports 0 of either.
#[test]
fn a_gpu_with_other_processors_is_refused() {
    let known = |n, shared| processors_known(n, shared).is_ok();
    assert!(known(132, 233_472) && known(MOST_PROCESSORS, MOST_PROCESSOR_SHARED) && known(1, 1));
    // A report of 0 is refused, not taken as a GPU within the bounds.
    assert!(!known(0, 233_472) && !known(132, 0) && !known(0, 0));
    assert!(
        !known(MOST_PROCESSORS + 1, MOST_PROCESSOR_SHARED)
            && !known(MOST_PROCESSORS, MOST_PROCESSOR_SHARED + 1)
    );
    let why = processors_known(1025, 233_472).expect_err("one more than there is room for");
    assert!(
        matches!(&why, FfiErr::DeviceTargetName(said) if said.contains("1025 processors")),
        "{why:?}"
    );
}
