//! The symbol check of every pinned lookup (`PinnedLibrary::get`, `PinnedTree::get_in`,
//! `inside_or_refuse`), the function check before a typed call (`PinnedLibrary::function_address`),
//! and the pinned tuner plug-in (`PinnedTuner`).
use crate::pinned_lib::inside_or_refuse;
use crate::{FfiErr, LoaderEnv, PinnedBytes, PinnedLibrary, PinnedTree, PinnedTuner, ReviewedTuner};
use coral_tcb::digest::sha256;
use std::ffi::c_int;

/// A tiny shared library whose probe calls libc's `malloc`, so libc is one of its `DT_NEEDED`
/// objects and `dlsym` on its handle finds `malloc` there, outside the library.
fn probe_so(dir: &std::path::Path, name: &str) -> Vec<u8> {
    let c = dir.join(format!("{name}.c"));
    let src =
        "#include <stdlib.h>\nint coral_probe(void) { void *p = malloc(1); free(p); return 7; }\n";
    std::fs::write(&c, src).expect("c");
    let so = dir.join(name);
    let ok = std::process::Command::new("cc")
        .args(["-shared", "-fPIC", "-o"])
        .arg(&so)
        .arg(&c)
        .status()
        .expect("cc runs (the toolchain's linker driver)")
        .success();
    assert!(ok, "cc builds {name}");
    std::fs::read(&so).expect("so")
}

fn outside(r: Result<impl Sized, FfiErr>) -> bool {
    matches!(&r, Err(FfiErr::ClosureOutside(w)) if w.contains("outside its loaded segments"))
}

type Probe = unsafe extern "C" fn() -> c_int;
type Malloc = unsafe extern "C" fn(usize) -> *mut std::ffi::c_void;

/// The check alone, with a fake resolver: the resolved address is handed to the segment check,
/// accepted only when it passes; planted control: an address the check refuses is refused, whatever
/// symbol it was resolved for.
#[test]
fn a_resolved_address_the_segment_check_refuses_is_refused() {
    fn here() {}
    let f = here as fn();
    let at = f as usize;
    assert!(inside_or_refuse(f, |a| if a == at {
        Ok(())
    } else {
        Err(FfiErr::ClosureOutside("no".into()))
    })
    .is_ok());
    let r = inside_or_refuse(f, |a| {
        if a == at + 1 {
            Ok(())
        } else {
            Err(FfiErr::ClosureOutside("no".into()))
        }
    });
    assert!(
        matches!(r, Err(FfiErr::ClosureOutside(_))),
        "an address outside the accepted range"
    );
}

/// A pinned library's own symbol resolves through `PinnedLibrary::get` and a tree library's through
/// `PinnedTree::get_in`; planted control: libc's `malloc`, which `dlsym` on the same handle finds
/// in a dependency, is refused by both.
#[test]
fn a_symbol_resolved_outside_the_pinned_object_is_refused() {
    let work = std::env::temp_dir().join(format!("coral-pinned-lib-test-{}", std::process::id()));
    std::fs::create_dir_all(&work).expect("work dir");
    let bytes = probe_so(&work, "libcoral_pinlib.so");
    let pin = sha256(&bytes);
    let b = PinnedBytes::check(&bytes, &pin).expect("pinned");
    let lib = PinnedLibrary::open_with_env(&b, &LoaderEnv::default()).expect("loads");
    // SAFETY: the probe library defines `int coral_probe(void)`; libc defines `void *malloc(size_t)`.
    let own = unsafe { lib.get::<Probe>("coral_probe") }.expect("the library's own symbol");
    // SAFETY: as above.
    assert_eq!(unsafe { own() }, 7);
    // SAFETY: as above.
    assert!(
        outside(unsafe { lib.get::<Malloc>("malloc") }),
        "a dependency's symbol through the pinned handle"
    );

    let name = "libcoral_pintree.so";
    let tree = PinnedTree::build_with_env(&[(name, &b)], &LoaderEnv::default()).expect("builds");
    let (tlib, _) = tree.open_library(name).expect("loads");
    // SAFETY: as above.
    assert!(
        unsafe { tree.get_in::<Probe>(&tlib, name, "coral_probe") }.is_ok(),
        "the tree library's own symbol"
    );
    // SAFETY: as above.
    assert!(
        outside(unsafe { tree.get_in::<Malloc>(&tlib, name, "malloc") }),
        "a dependency's symbol via get_in"
    );
    std::fs::remove_dir_all(&work).ok();
}

/// Build a tiny plugin named `name` in `dir` from C source `src`, returning its bytes.
pub(crate) fn plugin_so(dir: &std::path::Path, name: &str, src: &str) -> Vec<u8> {
    let c = dir.join(format!("{name}.c"));
    std::fs::write(&c, src).expect("c");
    let so = dir.join(name);
    let ok = std::process::Command::new("cc")
        .args(["-shared", "-fPIC", "-o"])
        .arg(&so)
        .arg(&c)
        .status()
        .expect("cc runs (the toolchain's linker driver)")
        .success();
    assert!(ok, "cc builds {name}");
    std::fs::read(&so).expect("so")
}

/// A tiny plugin built from C source `src`, loaded under its own pin.
fn sealed(dir: &std::path::Path, name: &str, src: &str) -> PinnedLibrary {
    let bytes = plugin_so(dir, name, src);
    let b = PinnedBytes::check(&bytes, &sha256(&bytes)).expect("pinned");
    PinnedLibrary::open_with_env(&b, &LoaderEnv::default()).expect("seals and loads")
}

fn not_a_function(r: Result<impl Sized, FfiErr>, why: &str) -> bool {
    matches!(&r, Err(FfiErr::NotAFunction { symbol, reason }) if symbol == "coral_tuner_live" && reason.contains(why))
}

/// `function_address` admits only the start of a function symbol of the library's own object.
/// Planted controls, each refused before anything could call it: the name bound to a data object
/// (as a plugin descriptor is), and absent. An alias of a function is admitted (it is that
/// function), at the function's own address.
#[test]
fn the_function_address_is_only_a_function_of_the_library() {
    let work =
        std::env::temp_dir().join(format!("coral-sealed-plugin-test-{}", std::process::id()));
    std::fs::create_dir_all(&work).expect("work dir");
    let ok = sealed(
        &work,
        "libcoral_tuner_ok.so",
        "unsigned long coral_tuner_live(void) { return 7; }\n",
    );
    assert!(
        ok.function_address("coral_tuner_live").is_ok(),
        "the positive control: the function's start"
    );

    let data = sealed(
        &work,
        "libcoral_tuner_data.so",
        "unsigned long coral_tuner_live = 7;\n",
    );
    assert!(
        not_a_function(
            data.function_address("coral_tuner_live"),
            "ELF symbol type 1"
        ),
        "a data object"
    );

    let inner = "unsigned long other(void) { return 1; }\n\
                 extern unsigned long coral_tuner_live(void) __attribute__((alias(\"other\")));\n";
    let alias = sealed(&work, "libcoral_tuner_alias.so", inner);
    assert_eq!(
        alias.function_address("coral_tuner_live").ok(),
        alias.function_address("other").ok(),
        "an alias of a function is that function"
    );
    assert!(alias.function_address("other").is_ok());

    let none = sealed(
        &work,
        "libcoral_tuner_none.so",
        "unsigned long coral_tuner_calls(void) { return 0; }\n",
    );
    assert!(
        matches!(
            none.function_address("coral_tuner_live"),
            Err(FfiErr::SymbolMissing { .. })
        ),
        "absent"
    );
    std::fs::remove_dir_all(&work).ok();
}

/// The function check alone, on libc: `getpid` is a function symbol of libc starting at its
/// address; `environ` (a data object), an address one byte into `getpid`, and `getpid` judged
/// against another object's base are refused.
#[test]
fn the_function_check_refuses_data_and_interior_addresses() {
    use crate::pinned_lib::function_entry;
    let libc = crate::LoadedLibrary::open("libc.so.6").expect("libc");
    let getpid = libc.address("getpid").expect("getpid");
    let environ = libc.address("environ").expect("environ");
    let base = crate::pinned_tree::object_base(getpid as usize).expect("libc's base");
    assert!(
        function_entry(getpid as usize, "getpid", base).is_ok(),
        "the positive control"
    );
    let other = function_entry(getpid as usize, "getpid", base + 4096);
    assert!(
        matches!(&other, Err(FfiErr::NotAFunction { reason, .. }) if reason.contains("not the expected")),
        "{other:?}"
    );
    let data = function_entry(environ as usize, "environ", base);
    assert!(
        matches!(data, Err(FfiErr::NotAFunction { .. })),
        "a data object"
    );
    assert!(
        matches!(
            function_entry(getpid as usize + 1, "getpid", base),
            Err(FfiErr::NotAFunction { .. })
        ),
        "an address inside the function"
    );
}

/// The owner of the function: `dlsym` on the library's handle also searches its `DT_NEEDED`
/// objects, so a plugin that defines no `coral_tuner_live` but links a library that does would
/// resolve the dependency's function. Planted control: that dependency's function (a real
/// `STT_FUNC` at its symbol's start) is refused by the owner segment check (it lies outside the
/// library's own loaded segments), and `function_entry` alone refuses it against the library's
/// base. A missing symbol or a failed load fails the test.
#[test]
fn a_function_resolved_in_a_dependency_is_refused() {
    let work = std::env::temp_dir().join(format!(
        "coral-sealed-plugin-dep-test-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&work).expect("work dir");
    let dep_c = work.join("dep.c");
    std::fs::write(
        &dep_c,
        "unsigned long coral_tuner_live(void) { return 9; }\n",
    )
    .expect("c");
    let dep = work.join("libcoral_tuner_dep.so");
    let cc = |args: &[&std::ffi::OsStr]| {
        let ok = std::process::Command::new("cc")
            .args(args)
            .status()
            .expect("cc runs")
            .success();
        assert!(ok, "cc builds {args:?}");
    };
    cc(&[
        "-shared".as_ref(),
        "-fPIC".as_ref(),
        "-o".as_ref(),
        dep.as_os_str(),
        dep_c.as_os_str(),
    ]);
    let plugin_c = work.join("plugin.c");
    let src = "extern unsigned long coral_tuner_live(void);\nunsigned long coral_tuner_uses(void) { return coral_tuner_live(); }\n";
    std::fs::write(&plugin_c, src).expect("c");
    let plugin = work.join("libcoral_tuner_needs_dep.so");
    let rpath = format!("-Wl,-rpath,{}", work.display());
    let libdir = format!("-L{}", work.display());
    cc(&[
        "-shared".as_ref(),
        "-fPIC".as_ref(),
        "-o".as_ref(),
        plugin.as_os_str(),
        plugin_c.as_os_str(),
        libdir.as_ref(),
        "-lcoral_tuner_dep".as_ref(),
        rpath.as_ref(),
    ]);
    let bytes = std::fs::read(&plugin).expect("so");
    let b = PinnedBytes::check(&bytes, &sha256(&bytes)).expect("pinned");
    let sealed = PinnedLibrary::open_with_env(&b, &LoaderEnv::default()).expect("seals and loads");

    // The lookup does find the dependency's function, and judged against the dependency's own base
    // the function check admits it: only a check of the owner stands between it and a call.
    // (Opening the plugin's own `/proc/self/fd/N` path returns the object already loaded.)
    let handle = crate::LoadedLibrary::open(&sealed.sealed_path().expect("path"))
        .expect("the loaded plugin");
    let raw = handle
        .address("coral_tuner_live")
        .expect("dlsym finds the dependency's") as usize;
    let dep_base = crate::pinned_tree::object_base(raw).expect("the dependency's base");
    let own = handle
        .address("coral_tuner_uses")
        .expect("the plugin's own function") as usize;
    let plugin_base = crate::pinned_tree::object_base(own).expect("the plugin's base");
    assert!(
        crate::pinned_lib::function_entry(raw, "coral_tuner_live", dep_base).is_ok(),
        "the dependency's function"
    );
    let alone = crate::pinned_lib::function_entry(raw, "coral_tuner_live", plugin_base);
    assert!(
        not_a_function(alone, "not the expected"),
        "the function check alone, against the plugin"
    );
    assert!(
        outside(sealed.function_address("coral_tuner_live")),
        "the dependency's function is refused"
    );
    std::fs::remove_dir_all(&work).ok();
}

/// The executable-segment check: a function symbol of the library's own object that lies in a
/// non-executable segment (an `STT_FUNC` symbol placed in `.data`, so `function_entry` alone admits
/// it) is refused.
#[test]
fn a_function_symbol_in_a_non_executable_segment_is_refused() {
    let work = std::env::temp_dir().join(format!(
        "coral-sealed-plugin-nx-test-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&work).expect("work dir");
    let src =
        "__asm__(\".data\\n.globl coral_tuner_live\\n.type coral_tuner_live, @function\\n\"\n\
               \"coral_tuner_live:\\n.quad 7\\n.size coral_tuner_live, 8\\n.text\\n\");\n";
    let nx = sealed(&work, "libcoral_tuner_nx.so", src);
    let handle =
        crate::LoadedLibrary::open(&nx.sealed_path().expect("path")).expect("the loaded plugin");
    let raw = handle
        .address("coral_tuner_live")
        .expect("the plugin's own symbol") as usize;
    let base = crate::pinned_tree::object_base(raw).expect("the plugin's base");
    assert!(
        crate::pinned_lib::function_entry(raw, "coral_tuner_live", base).is_ok(),
        "STT_FUNC at its start"
    );
    assert!(
        not_a_function(nx.function_address("coral_tuner_live"), "not executable"),
        "a function symbol in .data"
    );
    std::fs::remove_dir_all(&work).ok();
}

/// **Refusal site `path` of this crate, as [`coral_control_evidence::control`] records it**:
/// `<crate>::<path>`, with the crate's name taken from the build, so it follows a rename of the
/// crate.
fn site(path: &str) -> String {
    format!("{}::{path}", env!("CARGO_CRATE_NAME"))
}

/// Negative controls of the symbol lookup's refusal site (`LoadedLibrary::address`, which `get`
/// converts): a name that branches a stream capture is refused by name, a missing name is refused,
/// where `getpid` resolves.
#[test]
fn negative_control_the_address_lookup_refuses_capture_names_and_missing_symbols() {
    use coral_control_evidence::control;
    let libc = crate::LoadedLibrary::open("libc.so.6").expect("libc");
    let site = &site("address");
    control(
        site,
        "SymbolRefused",
        || libc.address("getpid"),
        || libc.address("cuStreamWaitValue32"),
    );
    control(
        site,
        "SymbolMissing",
        || libc.address("getpid"),
        || libc.address("coral_no_such_symbol_anywhere"),
    );
}

/// Negative controls of the function lookup's refusal sites: the function check refuses a data
/// object (libc's `environ`) where `getpid` passes; `function_address` refuses a function symbol in
/// a non-executable segment where a real function's start is admitted; the pin check refuses bytes
/// under another pin where their own pin passes; the tree's path lookup refuses a path not in the
/// tree.
#[test]
fn negative_control_the_function_lookup_refuses_data_non_executable_and_unknown() {
    use coral_control_evidence::control;
    let libc = crate::LoadedLibrary::open("libc.so.6").expect("libc");
    let getpid = libc.address("getpid").expect("getpid") as usize;
    let environ = libc.address("environ").expect("environ") as usize;
    let base = crate::pinned_tree::object_base(getpid).expect("libc's base");
    let entry = crate::pinned_lib::function_entry;
    control(
        &site("pinned_lib::function_entry"),
        "NotAFunction",
        || entry(getpid, "getpid", base),
        || entry(environ, "environ", base),
    );

    let work = std::env::temp_dir().join(format!("coral-sealed-plugin-ctl-{}", std::process::id()));
    std::fs::create_dir_all(&work).expect("work dir");
    let ok = sealed(
        &work,
        "libcoral_tuner_ctl_ok.so",
        "unsigned long coral_tuner_live(void) { return 7; }\n",
    );
    let src =
        "__asm__(\".data\\n.globl coral_tuner_live\\n.type coral_tuner_live, @function\\n\"\n\
               \"coral_tuner_live:\\n.quad 7\\n.size coral_tuner_live, 8\\n.text\\n\");\n";
    let nx = sealed(&work, "libcoral_tuner_ctl_nx.so", src);
    control(
        "coral_driver_ffi::pinned_lib::function_address",
        "NotAFunction",
        || ok.function_address("coral_tuner_live").map(|a| a as usize),
        || nx.function_address("coral_tuner_live").map(|a| a as usize),
    );

    control(
        &site("pinned_lib::pinned"),
        "PinMismatch",
        || crate::pinned_lib::pinned(b"bytes", &sha256(b"bytes")).map(|_| ()),
        || crate::pinned_lib::pinned(b"bytes", &sha256(b"other bytes")).map(|_| ()),
    );

    let env = LoaderEnv::default();
    let checked = PinnedBytes::check(b"bytes", &sha256(b"bytes")).expect("pinned");
    let tree = PinnedTree::build_with_env(&[("lib.so", &checked)], &env).expect("tree");
    control(
        &site("pinned_tree::fd_path_of"),
        "InvalidLibraryName",
        || tree.fd_path_of("lib.so"),
        || tree.fd_path_of("other.so"),
    );
    std::fs::remove_dir_all(&work).ok();
}

/// A stand-in for a vendor's reviewed plug-in, at a digest that no file has.
pub(crate) struct Named;
// SAFETY: no file has this digest, so nothing is called by this pin.
unsafe impl ReviewedTuner for Named {
    const SHA256: [u8; 32] = [7; 32];
}

/// **Only the plug-in that its vendor names loads**: another file is refused before any load,
/// whatever its own digest. Control: checked against its own digest, the same file loads.
#[test]
fn a_tuner_off_its_vendors_pin_is_refused_before_it_loads() {
    let work = std::env::temp_dir().join(format!("coral-tuner-pin-test-{}", std::process::id()));
    std::fs::create_dir_all(&work).expect("work dir");
    let bytes = plugin_so(
        &work,
        "libother.so",
        "unsigned long coral_tuner_live(void) { return 3; }\n",
    );
    let own = sha256(&bytes);
    let refused = |r: Result<PinnedTuner<Named>, FfiErr>| matches!(&r, Err(FfiErr::PinMismatch { expected, got }) if *expected == Named::SHA256 && *got == own);
    assert!(refused(PinnedTuner::open(&bytes)));
    assert!(refused(PinnedTuner::load(
        &bytes,
        &Named::SHA256,
        |_| unreachable!("it was loaded")
    )));
    let loaded = PinnedTuner::<Named>::load(&bytes, &own, |b| {
        PinnedLibrary::open_with_env(b, &LoaderEnv::default())
    });
    assert!(loaded.is_ok_and(|t| t.digest() == own));
    std::fs::remove_dir_all(&work).ok();
}

/// **The count comes from the plug-in's own function**, and the path for the collective library is
/// the sealed file's. Controls, each refused before any call: the name bound to a data object, and
/// the name absent.
#[test]
fn a_tuners_count_is_read_from_its_own_function() {
    let work = std::env::temp_dir().join(format!("coral-tuner-count-test-{}", std::process::id()));
    std::fs::create_dir_all(&work).expect("work dir");
    let tuner = |name: &str, src: &str| {
        let bytes = plugin_so(&work, name, src);
        let env = LoaderEnv::default();
        PinnedTuner::<Named>::load(&bytes, &sha256(&bytes), |b| {
            PinnedLibrary::open_with_env(b, &env)
        })
        .expect("loads")
    };
    let ok = tuner(
        "libok.so",
        "unsigned long coral_tuner_live(void) { return 7; }\n",
    );
    assert_eq!(ok.live_communicators().ok(), Some(7));
    assert!(ok.path().starts_with("/proc/self/fd/"), "{}", ok.path());
    let data = tuner("libdata.so", "unsigned long coral_tuner_live = 7;\n");
    assert!(not_a_function(
        data.live_communicators(),
        "ELF symbol type 1"
    ));
    let none = tuner(
        "libnone.so",
        "unsigned long coral_tuner_calls(void) { return 0; }\n",
    );
    assert!(matches!(
        none.live_communicators(),
        Err(FfiErr::SymbolMissing { .. })
    ));
    std::fs::remove_dir_all(&work).ok();
}
