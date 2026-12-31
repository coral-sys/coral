//! **A CUDA GPU and cuBLASLt opened by the backend's own calls** (`vendor::open_cuda`,
//! `vendor::open_cublaslt`; compiled only with `--cfg coral_fake_driver`), over small C libraries
//! in the places of the CUDA runtime, NVIDIA's driver and cuBLASLt (ffi-fakes's `stand_ins`), on a
//! made-up machine: a folder with the driver and its version in it. A library from outside stops it
//! at each of the three places where the backend looks. Each case is a process of its own, since a
//! process opens CUDA once. It shows nothing about CUDA.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

#[cfg(coral_fake_driver)]
mod with_the_fakes {
    use coral_driver_cuda::{CudaClosure, DriverBuild};
    use coral_backend_cuda::CudaGpu;
    use coral_backend_cuda::vendor::{
        open_cublaslt, open_cuda, open_cuda_with_untested_driver, untested_driver,
    };
    use coral_backend_gpu::backend::vendor::target;
    use coral_backend_gpu::device::{JOB_ENV, LEASE_ENV, REQUIRE_LEASE_ENV};
    use coral_fake_driver::stand_in::code_object;
    use coral_ffi_fakes::stand_ins::{
        fake_cuda_libraries, AT_BLASLT, AT_KERNEL, AT_SECOND_HANDLE, AT_START, DRIVER_OTHER,
        GPU_NAME,
    };
    use coral_ffi_fakes::stub_library::bound_symbols;
    use coral_runtime_plugin::plugin::pinned::PinnedFile;
    use coral_tcb::digest::sha256;
    use std::path::Path;
    use std::process::Command;

    pub const NAME: &str = "a_cuda_gpu_opens_from_its_pins_and_nothing_else";
    /// In a child: the folder of the libraries, with the machine beside them.
    const DIR: &str = "CORAL_TEST_OPEN_CUDA";
    /// In a child: how many GPUs it opens.
    const GPUS: &str = "CORAL_TEST_OPEN_CUDA_GPUS";
    const VERSION: &str = "580.196.07";
    /// The version of the machine beside it, whose driver is not the listed one.
    const UNLISTED: &str = "595.45.04";
    /// In a child: set when that machine is opened, with an untested driver allowed.
    const UNTESTED: &str = "CORAL_TEST_OPEN_CUDA_UNTESTED";
    const RUNTIME: &str = "libcudart.so.13";
    const BLASLT: &str = "libcublasLt.so.13";

    fn pinned(dir: &Path, name: &str) -> PinnedFile {
        let bytes = std::fs::read(dir.join(name)).expect("the library");
        let pin = sha256(&bytes);
        (name.into(), bytes, pin)
    }

    /// GPUs, cuBLASLt on all of them, then two kernels on the first: what each step says, up to the
    /// first refusal.
    fn open_all(dir: &Path, gpus: i32) -> Result<(), String> {
        let runtime = [pinned(dir, RUNTIME)];
        let others = vec![(DRIVER_OTHER, pinned(dir, DRIVER_OTHER).2)];
        let libcuda = pinned(dir, "libcuda.so.1").2;
        let driver = DriverBuild {
            version: VERSION,
            sha256: libcuda,
            others: Box::leak(others.into()),
            for_nccl: &[],
        };
        // The made-up machine: the backend's own open below asks for the same files and driver, and
        // gets this set.
        let files = [(RUNTIME, &runtime[0].1[..], runtime[0].2)];
        let root = dir.join("root");
        let set = CudaClosure::require_under(&files, &[driver], root.to_str().expect("a path"))
            .expect("the set opens");

        let other_driver = DriverBuild {
            version: "590.48.01",
            ..driver
        };
        assert!(
            open_cuda(0, &runtime, &[other_driver], 1).is_err(),
            "a list without the driver"
        );
        assert!(open_cuda(0, &runtime, &[], 1).is_err(), "an empty list");
        let opened: Result<Vec<CudaGpu>, String> = (0..gpus)
            .map(|gpu| open_cuda(gpu, &runtime, &[driver], 1).map_err(|e| e.why))
            .collect();
        let mut opened = opened.map_err(|e| format!("a GPU: {e}"))?;
        let gpu = &opened[0];
        assert_eq!(gpu.libraries_digest(), Some(set.digest()));
        assert_eq!(gpu.device_name().as_deref(), Some(GPU_NAME));
        assert_eq!(target(gpu), "cuda:sm_90");

        let file = pinned(dir, BLASLT);
        let mut off = file.clone();
        off.1.push(0);
        let refused = open_cublaslt(&mut opened, &off).expect_err("a file off its pin");
        assert!(
            refused.contains(", not the pin ") && opened[0].blaslt_digest().is_none(),
            "{refused}"
        );
        assert_eq!(open_cublaslt(&mut [], &file), Ok(()), "no GPU needs none");
        open_cublaslt(&mut opened, &file).map_err(|e| format!("cuBLASLt: {e}"))?;
        assert!(
            opened.iter().all(|gpu| gpu.blaslt_digest() == Some(file.2)),
            "each GPU has the library"
        );
        let refused = open_cublaslt(&mut opened, &file).expect_err("once a GPU");
        assert!(refused.contains("AlreadyOpen"), "{refused}");

        let mut load = |symbol: &std::ffi::CStr| {
            let code = code_object(symbol.to_str().expect("a name"), "abi 0 8\n", "none")
                .expect("a code object");
            opened[0]
                .load(&code, &sha256(&code), symbol, [1; 3], 0)
                .map(drop)
        };
        // The second is asked too: a refused load leaves no kernel, so the look is not passed over.
        match (load(c"first"), load(c"second")) {
            (Ok(()), Ok(())) => Ok(()),
            both => Err(format!("a kernel: {both:?}")),
        }
    }

    /// **On a driver that is on no list a GPU opens by its own call alone**: the call for listed
    /// drivers refuses it, before and after.
    fn open_on_an_untested_driver(dir: &Path) -> Result<(), String> {
        let runtime = [pinned(dir, RUNTIME)];
        let driver = DriverBuild {
            version: VERSION,
            sha256: pinned(dir, "libcuda.so.1").2,
            others: Box::leak(vec![(DRIVER_OTHER, pinned(dir, DRIVER_OTHER).2)].into()),
            for_nccl: &[],
        };
        let files = [(RUNTIME, &runtime[0].1[..], runtime[0].2)];
        let root = dir.join("untested");
        let root = root.to_str().expect("a path");
        assert!(CudaClosure::require_under(&files, &[driver], root).is_err());
        assert_eq!(untested_driver(), None);
        CudaClosure::require_with_untested_driver_under(&files, &[driver], 580, root)
            .map_err(|e| format!("the set: {e}"))?;
        assert!(open_cuda(0, &runtime, &[driver], 1).is_err());
        let gpu = open_cuda_with_untested_driver(0, &runtime, &[driver], 580, 1)
            .map_err(|e| format!("a GPU: {}", e.why))?;
        assert_eq!(gpu.device_name().as_deref(), Some(GPU_NAME));
        assert!(untested_driver().is_some_and(|d| d.0 == UNLISTED));
        Ok(())
    }

    /// What a process says that opens `gpus` GPUs, one of whose libraries loads another as `loads`
    /// says, in a job's GPU lease.
    fn startup_output(dir: &Path, gpus: &str, loads: Option<(&str, &Path)>) -> String {
        startup_with(dir, gpus, loads, &[(LEASE_ENV, "7"), (JOB_ENV, "7")])
    }

    /// The same with these variables of the lease, and no other.
    fn startup_with(
        dir: &Path,
        gpus: &str,
        loads: Option<(&str, &Path)>,
        lease: &[(&str, &str)],
    ) -> String {
        let mut child = Command::new(std::env::current_exe().expect("this test binary"));
        child
            .args(["--exact", NAME, "--nocapture"])
            .env_clear()
            .env("TMPDIR", dir)
            .env(DIR, dir)
            .env(GPUS, gpus);
        child.envs(lease.iter().copied()).envs(loads);
        let out = child.output().expect("the child runs");
        let (said, err) = (
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr),
        );
        assert!(out.status.success(), "{said}\n{err}");
        let line = said.lines().find_map(|l| l.split_once("startup: "));
        format!(
            "{}\n{err}",
            line.unwrap_or_else(|| panic!("the child opened nothing: {said}"))
                .1
        )
    }

    pub fn a_cuda_gpu_opens_from_its_pins_and_nothing_else() {
        if let Some(dir) = std::env::var_os(DIR) {
            let gpus = std::env::var(GPUS)
                .ok()
                .and_then(|n| n.parse().ok())
                .expect("a number");
            let open = || match std::env::var_os(UNTESTED) {
                Some(_) => open_on_an_untested_driver(Path::new(&dir)),
                None => open_all(Path::new(&dir), gpus),
            };
            println!(
                "\nstartup: {}",
                open().map_or_else(|e| e, |()| "all open".into())
            );
            return;
        }
        let dir = std::env::temp_dir().join(format!("coral-open-cuda-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a folder");
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../std/drivers/cuda/src");
        fake_cuda_libraries(&dir, bound_symbols(&src).expect("read src")).expect("the libraries");
        let (folder, proc) = (
            dir.join("root/usr/lib64"),
            dir.join("root/proc/driver/nvidia"),
        );
        for d in [&folder, &proc] {
            std::fs::create_dir_all(d).expect("the machine");
        }
        for name in ["libcuda.so.1", DRIVER_OTHER] {
            std::fs::copy(dir.join(name), folder.join(name)).expect("the driver");
        }
        std::fs::write(
            proc.join("version"),
            format!("NVRM version: NVIDIA  {VERSION}  Release\n"),
        )
        .expect("its version");

        for gpus in ["1", "2"] {
            let said = startup_output(&dir, gpus, None);
            assert!(said.starts_with("all open\n"), "{gpus} GPUs: {said}");
        }
        // On hardware of one's own no variable of the lease is set, and all opens as in a job. When
        // a lease is required, or is half given, the first GPU is refused.
        let said = startup_with(&dir, "2", None, &[]);
        assert!(
            said.starts_with("all open\n"),
            "no lease and no job: {said}"
        );
        for (lease, why) in [
            ([(REQUIRE_LEASE_ENV, "1")], "a GPU: a GPU lease is required"),
            (
                [(JOB_ENV, "7")],
                "a GPU: SLURM_JOB_ID is 7 and CORAL_GPU_LEASE is not set",
            ),
            (
                [(LEASE_ENV, "7")],
                "a GPU: CORAL_GPU_LEASE is 7 and SLURM_JOB_ID is not set",
            ),
        ] {
            let said = startup_with(&dir, "1", None, &lease);
            assert!(said.starts_with(why), "{lease:?}: {said}");
        }
        // The same libraries as another driver: each a link to a file with that version in its
        // name.
        let other = dir.join("untested");
        let (folder, proc) = (other.join("usr/lib64"), other.join("proc/driver/nvidia"));
        for d in [&folder, &proc] {
            std::fs::create_dir_all(d).expect("the machine");
        }
        for name in ["libcuda.so.1", DRIVER_OTHER] {
            let real = name.replace(".so.1", &format!(".so.{UNLISTED}"));
            std::fs::copy(dir.join(name), folder.join(&real)).expect("the driver");
            std::os::unix::fs::symlink(real, folder.join(name)).expect("the link");
        }
        std::fs::write(
            proc.join("version"),
            format!("NVRM version: NVIDIA  {UNLISTED}  Release\n"),
        )
        .expect("its version");
        let said = startup_output(&dir, "1", Some((UNTESTED, Path::new("1"))));
        assert!(said.starts_with("all open\n"), "{said}");

        let outside = dir.join("liboutside.so");
        let later = format!("{} was loaded after the open", outside.display());
        for (at, who) in [
            (AT_START, "a GPU: "),
            (AT_BLASLT, "cuBLASLt: "),
            (AT_KERNEL, "a kernel: (Err("),
        ] {
            let said = startup_output(&dir, "1", Some((at, &outside)));
            assert!(
                said.starts_with(who) && said.contains(&later),
                "{at}: {said}"
            );
            // The GPU was open by then: its refusal ends it, and it came to rest.
            assert!(!said.contains("did not come to rest"), "{at}: {said}");
        }
        // What the second GPU's handle on cuBLASLt brings in is seen too.
        let two = startup_output(&dir, "2", Some((AT_SECOND_HANDLE, &outside)));
        assert!(
            two.starts_with("cuBLASLt: ") && two.contains(&later),
            "{two}"
        );
        std::fs::remove_dir_all(&dir).expect("the folder goes");
    }
}

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    coral_ffi_fakes::alone::alone(
        with_the_fakes::NAME,
        None,
        with_the_fakes::a_cuda_gpu_opens_from_its_pins_and_nothing_else,
    )
}

#[cfg(not(coral_fake_driver))]
fn main() {}
