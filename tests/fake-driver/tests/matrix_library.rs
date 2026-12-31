//! **hipBLASLt on every GPU of a process** (`vendor::open_hipblaslt`, the call that the MI210's
//! startup makes once its GPUs are open): the pinned tree is loaded for the first of two fake GPUs,
//! and the second takes a handle on it. The library is a stub of the test's, built with `cc`: each
//! entry point that the binding resolves is a function that does nothing, so no pick is admitted
//! here.
//!
//! The other tests' fake GPUs come with hipBLASLt functions of the fake in place of a loaded
//! library, so they never make this call.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]

use coral_backend_hip::vendor::open_hipblaslt;
use coral_driver_ffi::LOADER_ENV;
use coral_fake_driver::{fake_device_with, without_loader_variables};
use coral_ffi_fakes::stand_ins::BLASLT_ENTRIES;
use coral_ffi_fakes::stub_library::stub_bytes;
use coral_ffi_fakes::test_support::current_device;

const LIBRARY: &str = "libhipblaslt.so.1";

/// Both GPUs have the one pinned library. A file off its pin, a tree without the library, and a
/// second open are refused, and the refused tree leaves both GPUs without one.
#[test]
fn every_gpu_gets_the_one_pinned_library() {
    if !without_loader_variables("every_gpu_gets_the_one_pinned_library").expect("the child passes")
    {
        return;
    }
    let file = |name: &str, bytes: Vec<u8>| {
        let pin = coral_tcb::digest::sha256(&bytes);
        (name.to_string(), bytes, pin)
    };
    let tree = [
        file(LIBRARY, stub_bytes(&BLASLT_ENTRIES).expect("the stub")),
        file("hipblaslt/library/a.dat", b"one".to_vec()),
    ];
    let mut gpus = [0, 1].map(|gpu| fake_device_with(gpu, |_| {}).expect("a fake GPU"));

    let mut off = tree.clone();
    off[1].1 = b"two".to_vec();
    let refused = open_hipblaslt(&mut gpus, &off, LIBRARY).expect_err("a file off its pin");
    assert!(refused.contains(", not the pin "), "{refused}");
    let refused =
        open_hipblaslt(&mut gpus, &tree[1..], LIBRARY).expect_err("no library in the tree");
    assert!(refused.contains(LIBRARY), "{refused}");
    assert!(
        gpus.iter().all(|gpu| gpu.blaslt_digest().is_none()),
        "a refused tree is on no GPU"
    );

    open_hipblaslt(&mut gpus, &tree, LIBRARY).expect("the pinned tree");
    assert_eq!(
        current_device(),
        1,
        "GPU 1's handle was made last, on GPU 1"
    );
    let [first, second] = gpus.each_ref().map(|gpu| gpu.blaslt_digest());
    assert!(first.is_some() && first == second, "{first:?}, {second:?}");
    let refused = open_hipblaslt(&mut gpus, &tree, LIBRARY).expect_err("once a GPU");
    assert!(refused.contains("AlreadyOpen"), "{refused}");
    assert_eq!(
        open_hipblaslt(&mut [], &tree, LIBRARY),
        Ok(()),
        "no GPU needs none"
    );
}

/// Set in a child process: the test that it runs prints the refusal, for the parent to read.
const CHILD: &str = "CORAL_TEST_LOADER_REFUSED";

/// **A start with a variable of the loader is refused in the driver's words**, with what to do.
/// Each name is set in a process of its own, as a shell sets it, over a library that is the pinned
/// one. Control: with none of them it opens.
#[test]
fn a_loader_variable_is_refused_with_what_to_do() {
    let name = "a_loader_variable_is_refused_with_what_to_do";
    if std::env::var_os(CHILD).is_some() {
        let bytes = stub_bytes(&BLASLT_ENTRIES).expect("the stub");
        let pin = coral_tcb::digest::sha256(&bytes);
        let mut gpus = [fake_device_with(0, |_| {}).expect("a fake GPU")];
        let opened = open_hipblaslt(&mut gpus, &[(LIBRARY.to_string(), bytes, pin)], LIBRARY);
        println!("\nOPENING {opened:?}");
        return;
    }
    let started = |set: Option<&str>| {
        let mut child = std::process::Command::new(std::env::current_exe().expect("this program"));
        child.args(["--exact", name, "--nocapture"]).env(CHILD, "1");
        for v in LOADER_ENV {
            child.env_remove(v);
        }
        if let Some(v) = set {
            child.env(v, "/no/such/place");
        }
        let out = child.output().expect("the child runs");
        let said = String::from_utf8_lossy(&out.stdout).into_owned();
        let line = said.lines().find_map(|l| l.strip_prefix("OPENING "));
        line.unwrap_or_else(|| panic!("the child opened nothing: {said}"))
            .to_string()
    };
    for v in LOADER_ENV {
        let words = format!(
            "{v} is set: a pinned library reads no code, path or selection from the environment; unset it and start again"
        );
        assert_eq!(started(Some(v)), format!("{:?}", Err::<(), _>(words)));
    }
    assert_eq!(started(None), "Ok(())", "control");
}
