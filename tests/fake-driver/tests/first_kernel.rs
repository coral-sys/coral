//! **A GPU's first kernel load is followed by the look at what was loaded** (compiled only with
//! `--cfg coral_fake_driver`): the real startup and the real backend over a small C library in the
//! HIP runtime's place (ffi-fakes's `stand_ins`), which loads a library from outside when a kernel
//! is loaded. Each case is a process of its own. It shows nothing about a GPU.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

#[cfg(coral_fake_driver)]
mod with_the_fakes {
    use coral_backend_gpu::device::{JOB_ENV, LEASE_ENV};
    use coral_fake_driver::stand_in::code_object;
    use coral_ffi_fakes::stand_ins::{stand_ins, AT_KERNEL};
    use coral_ffi_fakes::stub_library::bound_symbols;
    use coral_runtime_plugin::plugin::pinned::PinnedFile;
    use std::path::Path;
    use std::process::Command;

    pub const NAME: &str = "the_first_kernel_load_is_followed_by_a_look";
    /// In a child: the folder of the libraries.
    const DIR: &str = "CORAL_TEST_FIRST_KERNEL";

    /// What two loads of kernels say on one GPU opened from the runtime in `dir`.
    fn two_loads(dir: &Path) -> String {
        let bytes = std::fs::read(dir.join("libamdhip64.so.7")).expect("the runtime");
        let sha256 = coral_tcb::digest::sha256(&bytes);
        let closure: [PinnedFile; 1] = [("libamdhip64.so.7".into(), bytes, sha256)];
        let mut gpu = coral_backend_hip::vendor::open_device(
            0,
            &closure,
            coral_device_mi210::pins::MOST_COPIES,
        )
        .expect("the GPU opens");
        let mut load = |symbol: &std::ffi::CStr| {
            let code = code_object(symbol.to_str().expect("a name"), "abi 0 8\n", "none")
                .expect("a code object");
            let pin = coral_tcb::digest::sha256(&code);
            gpu.load(&code, &pin, symbol, [1; 3], 0).map(drop)
        };
        // The second is asked too: a refused load leaves no kernel, so the look is not passed over.
        format!("{:?} {:?}", load(c"first").is_ok(), load(c"second").is_ok())
    }

    /// What a process says whose runtime loads `loads` at a kernel's load.
    fn loads(dir: &Path, loads: Option<&Path>) -> String {
        let mut child = Command::new(std::env::current_exe().expect("this test binary"));
        child
            .args(["--exact", NAME, "--nocapture"])
            .env_clear()
            .env("TMPDIR", dir)
            .env(DIR, dir);
        child
            .env(LEASE_ENV, "7")
            .env(JOB_ENV, "7")
            .envs(loads.map(|l| (AT_KERNEL, l)));
        let out = child.output().expect("the child runs");
        let said = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(
            out.status.success(),
            "{said}\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let line = said.lines().find_map(|l| l.split_once("loaded: "));
        line.unwrap_or_else(|| panic!("the child loaded nothing: {said}"))
            .1
            .to_string()
    }

    pub fn the_first_kernel_load_is_followed_by_a_look() {
        if let Some(dir) = std::env::var_os(DIR) {
            println!("\nloaded: {}", two_loads(Path::new(&dir)));
            return;
        }
        let dir = std::env::temp_dir().join(format!("coral-first-kernel-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a folder");
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../std/drivers/hip/src");
        stand_ins(&dir, bound_symbols(&src).expect("read src")).expect("the libraries");
        assert_eq!(loads(&dir, None), "true true");
        assert_eq!(loads(&dir, Some(&dir.join("liboutside.so"))), "false false");
        std::fs::remove_dir_all(&dir).expect("the folder goes");
    }
}

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    coral_ffi_fakes::alone::alone(
        with_the_fakes::NAME,
        None,
        with_the_fakes::the_first_kernel_load_is_followed_by_a_look,
    )
}

#[cfg(not(coral_fake_driver))]
fn main() {}
