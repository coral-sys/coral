//! **A collective library opens only with every entry point that a call may need**, over a stub
//! that exports C functions of these names (`stub_library`), eleven of them. A library without one
//! of them fails the open by that name, whichever it is, so no communicator is made that could not
//! be ended or used.
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]
use coral_driver_ffi::coll_lib::{CollLibrary, CollVendor};
use coral_driver_ffi::{CollEnv, CollEnvScope, FfiErr, PinnedBytes, PinnedLibrary};
use coral_ffi_fakes::stand_ins::COLLECTIVES;
use coral_ffi_fakes::stub_library::stub_bytes;
use std::process::Command;

static VENDOR: CollVendor = CollVendor {
    name: "a stub",
    files: ["lib", "plug-in"],
    types: [2, 7, 9],
    tuner: "NCCL_TUNER_PLUGIN",
    look: || Ok(()),
};

fn open(names: &[&str]) -> Result<CollLibrary, FfiErr> {
    let code = stub_bytes(names).expect("a stub library");
    // A check against another pin says the file's own digest.
    let own = PinnedBytes::check(&code, &[0; 32])
        .err()
        .expect("no file has it");
    let pinned = PinnedBytes::check(&code, &own).expect("its own digest");
    let scope = CollEnvScope {
        prefixes: &["CORAL_NO_SUCH_"],
        runtime: &[],
    };
    let env = CollEnv::new(scope, &[]).expect("an empty list");
    CollLibrary::open(&VENDOR, PinnedLibrary::open(&pinned)?, env)
}

#[test]
fn a_library_without_one_entry_point_does_not_open() {
    // Cargo sets `LD_LIBRARY_PATH`, and no pinned library opens in a process that started with it:
    // the test runs in a child without it.
    if std::env::var_os("LD_LIBRARY_PATH").is_some() {
        let mut child = Command::new(std::env::current_exe().expect("this program"));
        let out = child
            .env_remove("LD_LIBRARY_PATH")
            .output()
            .expect("the child runs");
        let said = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && said.contains("1 passed"),
            "{said}{}",
            String::from_utf8_lossy(&out.stderr)
        );
        return;
    }
    assert_eq!(
        open(&COLLECTIVES).err().map(|e| e.to_string()),
        None,
        "control: all of them, and so no `ncclCommDestroy`, which waits for a peer that may have died"
    );
    for missing in &COLLECTIVES {
        let rest: Vec<&str> = COLLECTIVES
            .iter()
            .copied()
            .filter(|n| n != missing)
            .collect();
        let why = open(&rest).err();
        assert!(
            matches!(&why, Some(FfiErr::SymbolMissing { symbol, .. }) if symbol == missing),
            "{missing}: {why:?}"
        );
    }
}
