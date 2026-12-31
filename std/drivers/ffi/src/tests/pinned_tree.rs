//! The pinned library tree's tests (`PinnedTree`): sealed bytes, closures, environment refusals,
//! later loads.
/// The pinned library tree: each file reads back as its checked bytes through its path in the
/// private directory, the bytes cannot be written (the memory file is sealed), the directory is
/// mode 0700, and once the directory is removed no path opens (a later lazy load fails closed).
/// Negative controls: a path that leaves the directory, an absolute path, an empty component, a
/// duplicate path and a character outside the allowed set are refused before anything is written.
#[test]
fn pinned_tree_serves_sealed_bytes_until_removed() {
    use crate::checks::loaded::tree_path_ok;
    use crate::{LoaderEnv, PinnedBytes, PinnedTree};
    use coral_tcb::digest::sha256;
    use std::io::{Read, Write};
    use std::os::unix::fs::PermissionsExt;
    let so = b"\x7fELF not a real library".to_vec();
    let dat = b"kernel object bytes".to_vec();
    let (so_pin, dat_pin) = (sha256(&so), sha256(&dat));
    let so_b = PinnedBytes::check(&so, &so_pin).expect("pinned");
    let dat_b = PinnedBytes::check(&dat, &dat_pin).expect("pinned");
    let mut tree = PinnedTree::build_with_env(
        &[("libx.so.1", &so_b), ("x/library/k_gfx90a.co", &dat_b)],
        &LoaderEnv::default(),
    )
    .expect("builds");
    let dir = tree.dir().expect("directory exists").to_path_buf();
    let mode = std::fs::metadata(&dir).expect("dir").permissions().mode() & 0o777;
    assert_eq!(mode, 0o700, "a private directory");
    let mut got = Vec::new();
    std::fs::File::open(dir.join("x/library/k_gfx90a.co"))
        .expect("opens")
        .read_to_end(&mut got)
        .expect("reads");
    assert_eq!(got, dat);
    let w = std::fs::OpenOptions::new()
        .write(true)
        .open(dir.join("libx.so.1"))
        .and_then(|mut f| f.write_all(b"evil"));
    assert!(w.is_err(), "a sealed memory file refuses writes");
    let digests: Vec<_> = tree.digests().collect();
    assert_eq!(
        digests,
        vec![("libx.so.1", so_pin), ("x/library/k_gfx90a.co", dat_pin)]
    );
    tree.remove_dir().expect("removes");
    assert!(!dir.exists(), "the directory is gone");
    assert!(
        std::fs::File::open(dir.join("x/library/k_gfx90a.co")).is_err(),
        "a later load fails closed"
    );
    assert!(
        tree.open_library("libx.so.1").is_err(),
        "no library opens after removal"
    );

    for bad in ["../escape", "/abs", "a//b", "a/./b", "sp ace", ""] {
        assert!(!tree_path_ok(bad), "{bad:?} is refused");
        assert!(
            PinnedTree::build_with_env(&[(bad, &dat_b)], &LoaderEnv::default()).is_err(),
            "{bad:?} builds nothing"
        );
    }
    assert!(
        PinnedTree::build_with_env(&[("a", &dat_b), ("a", &dat_b)], &LoaderEnv::default()).is_err(),
        "a duplicate path is refused"
    );
}

/// The closure check, by exact identity: a closure loaded wholly from the tree (each lib at exactly
/// its tree path, mapping its own sealed file) passes; objects outside the closure are ignored.
/// Planted controls: a tree lib loaded from outside the tree (the system copy), a second system
/// copy beside the tree's, a path under the tree's directory the tree never pinned, a tree lib not
/// loaded, a tree path mapping another file (a replaced link), and names that a prefix match would
/// confuse: `libfoo.so.2` does not satisfy a pin for `libfoo.so`, and a system `libfoo.so.2` beside
/// a pinned `libfoo.so` is refused (equal stems), while `libfoo.sort.so.1` is not taken for another
/// version of `libfoo.so`.
#[test]
fn a_closure_library_outside_the_tree_is_refused() {
    use crate::checks::loaded::check_tree;
    use crate::{pinned_tree::in_words, FileId, LoadedObject};
    let refused =
        |objects: &[LoadedObject], dir: &str, libs: &[(&str, FileId)], pinned: &[FileId]| {
            let why = check_tree(objects, dir, libs, pinned).err()?;
            Some(in_words(why, objects, libs).to_string())
        };
    let dir = "/tmp/coral-pinned-tree-abc123";
    let (hb, rr, omp, hip) = ((1, 1), (1, 2), (1, 3), (1, 9));
    let libs = [
        ("libhipblaslt.so.1", hb),
        ("librocroller.so.1", rr),
        ("llvm/lib/libomp.so", omp),
    ];
    let pinned = [hb, rr, omp, hip];
    let obj = |p: &str, id: (u64, u64)| (p.to_string(), Some(id));
    let ok = vec![
        obj("", (2, 1)),
        obj("/lib64/libc.so.6", (2, 2)),
        obj("/proc/self/fd/5", hip),
        obj("/tmp/coral-pinned-tree-abc123/libhipblaslt.so.1", hb),
        obj("/tmp/coral-pinned-tree-abc123/librocroller.so.1", rr),
        obj("/tmp/coral-pinned-tree-abc123/llvm/lib/libomp.so", omp),
        obj("/usr/lib/libfoo.sort.so.1", (2, 7)),
        obj("/usr/lib/libomp_target.so.5", (2, 8)),
    ];
    assert_eq!(refused(&ok, dir, &libs, &pinned), None);
    let mut system = ok.clone();
    system[4] = obj("/opt/rocm/core-10.2/lib/librocroller.so.1", (2, 3));
    assert!(refused(&system, dir, &libs, &pinned).is_some_and(|w| w.contains("not loaded")));
    let mut twice = ok.clone();
    twice.push(obj("/opt/rocm/core-10.2/lib/llvm/lib/libomp.so", (2, 4)));
    assert!(
        refused(&twice, dir, &libs, &pinned).is_some_and(|w| w.contains("second copy")),
        "a system copy"
    );
    let mut other_version = ok.clone();
    other_version.push(obj("/opt/rocm/lib/librocroller.so.0", (2, 5)));
    assert!(refused(&other_version, dir, &libs, &pinned).is_some_and(|w| w.contains("second copy")));
    let mut unpinned = ok.clone();
    unpinned.push(obj("/tmp/coral-pinned-tree-abc123/other/libx.so.1", (2, 6)));
    assert!(
        refused(&unpinned, dir, &libs, &pinned).is_some_and(|w| w.contains("not a pinned file"))
    );
    let missing: Vec<_> = ok
        .iter()
        .filter(|(p, _)| !p.contains("rocroller"))
        .cloned()
        .collect();
    assert!(refused(&missing, dir, &libs, &pinned).is_some_and(|w| w.contains("not loaded")));
    let mut swapped = ok.clone();
    swapped[3].1 = Some((2, 9));
    assert!(
        refused(&swapped, dir, &libs, &pinned).is_some_and(|w| w.contains("sealed memory file"))
    );
    let mut unmapped = ok.clone();
    unmapped[3].1 = None;
    assert!(
        refused(&unmapped, dir, &libs, &pinned).is_some(),
        "an unreadable mapping fails closed"
    );

    let mut replaced = ok.clone();
    replaced.push(obj(
        "/tmp/coral-pinned-tree-abc123/libhipblaslt.so.1",
        (2, 9),
    ));
    assert!(
        refused(&replaced, dir, &libs, &pinned).is_some_and(|w| w.contains("sealed memory file")),
        "a second object at a library's path, of another file"
    );

    // `libfoo.so.2` (even mapping the pinned bytes elsewhere) does not satisfy a pin for
    // `libfoo.so`.
    let foo = [("libfoo.so", (3, 1))];
    let pinned = [(3, 1)];
    let as_so2 = vec![obj("/tmp/coral-pinned-tree-abc123/libfoo.so.2", (3, 1))];
    assert!(
        refused(&as_so2, dir, &foo, &pinned).is_some_and(|w| w.contains("libfoo.so is not loaded"))
    );
    let beside = vec![
        obj("/tmp/coral-pinned-tree-abc123/libfoo.so", (3, 1)),
        obj("/usr/lib/libfoo.so.2", (2, 1)),
    ];
    assert!(
        refused(&beside, dir, &foo, &pinned).is_some_and(|w| w.contains("/usr/lib/libfoo.so.2"))
    );
    let sort = vec![
        obj("/tmp/coral-pinned-tree-abc123/libfoo.so", (3, 1)),
        obj("/usr/lib/libfoo.sort.so.1", (2, 1)),
    ];
    assert_eq!(
        refused(&sort, dir, &foo, &pinned),
        None,
        "libfoo.sort.so is another library"
    );
    // A directory that only shares a prefix with the tree's is not the tree.
    let near = vec![obj("/tmp/coral-pinned-tree-abc1234/libfoo.so", (2, 1))];
    assert!(refused(&near, dir, &foo, &pinned).is_some_and(|w| w.contains("not loaded")));
}

/// A shared object is classified by its ELF header, not its name: a real `ET_DYN` object named
/// `plugin.so` (no `lib` prefix) is a shared object, loaded from the tree and checked; planted
/// control: the same tree with `plugin.so` not loaded is refused, not passed over as a data file.
#[test]
fn a_shared_object_without_a_lib_name_is_checked() {
    use crate::{FfiErr, LoaderEnv, PinnedBytes, PinnedTree};
    use crate::checks::elf::loadable_here;
    use coral_tcb::digest::sha256;
    let work = std::env::temp_dir().join(format!("coral-plugin-test-{}", std::process::id()));
    std::fs::create_dir_all(&work).expect("work dir");
    let (bytes, _) = tiny_so(&work, "plugin.so");
    assert!(
        loadable_here(&bytes),
        "an x86-64 ET_DYN object, whatever its name"
    );
    let b = PinnedBytes::check(&bytes, &sha256(&bytes)).expect("pinned");
    let tree = PinnedTree::build_with_env(&[("plugins/plugin.so", &b)], &LoaderEnv::default())
        .expect("builds");
    let r = tree.check_loaded(&["plugins/plugin.so"]);
    assert!(
        matches!(&r, Err(FfiErr::ClosureOutside(w)) if w.contains("not loaded")),
        "{r:?}"
    );
    let (_lib, _) = tree.open_library("plugins/plugin.so").expect("loads");
    assert!(tree.check_loaded(&["plugins/plugin.so"]).is_ok());
    assert!(
        matches!(
            tree.check_loaded(&["plugin.so"]),
            Err(FfiErr::InvalidLibraryName(_))
        ),
        "a path not in the tree"
    );
    std::fs::remove_dir_all(&work).ok();
}

/// The shared loader refuses a loader variable set to a non-empty value (negative controls: a
/// search path, a preload, an audit library, and the non-empty values `:` and a space), so neither
/// cuBLASLt's one-file load nor hipBLASLt's tree takes a shared object from an unpinned path; one
/// set empty (which the loader ignores) and other variables pass. Judged on explicit environment
/// views: no test reads or writes the process environment.
#[test]
fn a_loader_variable_refuses_the_pinned_load() {
    use crate::{FfiErr, LoaderEnv, PinnedBytes, PinnedTree};
    use coral_tcb::digest::sha256;
    let env = |v: &[(&str, &str)]| {
        LoaderEnv::of(
            v.iter()
                .map(|(n, x)| (std::ffi::OsString::from(n), std::ffi::OsString::from(x))),
        )
    };
    let bytes = b"kernel object bytes".to_vec();
    let b = PinnedBytes::check(&bytes, &sha256(&bytes)).expect("pinned");
    for bad in ["LD_LIBRARY_PATH", "LD_PRELOAD", "LD_AUDIT"] {
        for value in ["/x", ":", " "] {
            let e = env(&[("PATH", "/bin"), (bad, value)]);
            assert_eq!(e.refused(), Some(bad), "{bad}={value:?} refused");
            let r = PinnedTree::build_with_env(&[("a", &b)], &e);
            assert!(
                matches!(&r, Err(FfiErr::EnvRefused(n)) if n == bad),
                "{bad}={value:?}: the build names it"
            );
        }
        assert_eq!(
            env(&[(bad, "")]).refused(),
            None,
            "{bad} set empty: the loader ignores it"
        );
    }
    assert_eq!(
        env(&[("PATH", "/bin"), ("LD_BIND_NOW", "1"), ("HOME", "/h")]).refused(),
        None
    );
}

/// The one real-environment check: this test binary, run again as a child process with
/// `LD_LIBRARY_PATH` set, is refused by `PinnedTree::build` (which reads the process environment)
/// naming it, also when the child takes it out of its environment first, since the loader has read
/// it at the start; without it, the build passes. The child runs [`child_builds_a_tree`] alone
/// (`--ignored --exact`); the parent never touches its own environment.
#[test]
fn the_process_loader_environment_is_read_by_build() {
    let run = |set: Option<&str>, gone: bool| {
        let mut c = std::process::Command::new(std::env::current_exe().expect("test binary"));
        c.args([
            "--ignored",
            "--exact",
            "tests::pinned_tree::child_builds_a_tree",
            "--nocapture",
        ]);
        c.env_remove("LD_PRELOAD").env_remove("LD_AUDIT");
        if gone {
            c.env("CORAL_TEST_LOADER_VARIABLE_GONE", "1");
        }
        match set {
            Some(v) => c.env("LD_LIBRARY_PATH", v),
            None => c.env_remove("LD_LIBRARY_PATH"),
        };
        let out = c.output().expect("child runs");
        String::from_utf8_lossy(&out.stdout).into_owned()
    };
    for gone in [false, true] {
        let said = run(Some("/opt/unpinned"), gone);
        assert!(
            said.contains("CHILD build refused LD_LIBRARY_PATH"),
            "taken out {gone}: {said}"
        );
    }
    assert!(run(None, false).contains("CHILD build ok"));
}

/// The child half of [`the_process_loader_environment_is_read_by_build`] (ignored unless run by
/// it).
#[test]
#[ignore = "run as a child process by the_process_loader_environment_is_read_by_build"]
fn child_builds_a_tree() {
    use crate::{FfiErr, PinnedBytes, PinnedTree};
    use coral_tcb::digest::sha256;
    if std::env::var_os("CORAL_TEST_LOADER_VARIABLE_GONE").is_some() {
        std::env::remove_var("LD_LIBRARY_PATH");
    }
    let bytes = b"kernel object bytes".to_vec();
    let b = PinnedBytes::check(&bytes, &sha256(&bytes)).expect("pinned");
    match PinnedTree::build(&[("a", &b)]) {
        Ok(_) => println!("CHILD build ok"),
        Err(FfiErr::EnvRefused(n)) => println!("CHILD build refused {n}"),
        Err(e) => println!("CHILD build failed {e}"),
    }
}

/// Build a tiny shared object named `name` in `dir` with the toolchain's `cc` (a real library the
/// loader maps; no soname, so two copies are two objects), returning its bytes and path.
fn tiny_so(dir: &std::path::Path, name: &str) -> (Vec<u8>, std::path::PathBuf) {
    let c = dir.join(format!("{name}.c"));
    std::fs::write(
        &c,
        format!(
            "int {}_probe(void) {{ return 7; }}\n",
            name.replace(['.', '-'], "_")
        ),
    )
    .expect("c");
    let so = dir.join(name);
    let ok = std::process::Command::new("cc")
        .args(["-shared", "-fPIC", "-o"])
        .arg(&so)
        .arg(&c)
        .status()
        .expect("cc runs (the toolchain's linker driver)")
        .success();
    assert!(ok, "cc builds {name}");
    (std::fs::read(&so).expect("so"), so)
}

/// The mapping check: a tree library loaded through its own link maps its sealed memory file and
/// passes; planted control: the same bytes, with the tree's link replaced (before the load) by one
/// to an identical copy outside the tree, map another file (another inode) and `check_loaded`
/// refuses them, though path and bytes match.
#[test]
fn a_swapped_tree_link_is_refused() {
    use crate::{FfiErr, LoaderEnv, PinnedBytes, PinnedTree};
    use coral_tcb::digest::sha256;
    let work = std::env::temp_dir().join(format!("coral-swap-test-{}", std::process::id()));
    std::fs::create_dir_all(&work).expect("work dir");
    for (name, swap) in [
        ("libcoral_swap_ok.so", false),
        ("libcoral_swap_bad.so", true),
    ] {
        let (bytes, path) = tiny_so(&work, name);
        let pin = sha256(&bytes);
        let b = PinnedBytes::check(&bytes, &pin).expect("pinned");
        let tree =
            PinnedTree::build_with_env(&[(name, &b)], &LoaderEnv::default()).expect("builds");
        if swap {
            let link = tree.dir().expect("dir").join(name);
            std::fs::remove_file(&link).expect("unlink");
            std::os::unix::fs::symlink(&path, &link).expect("relink to the copy outside the tree");
        }
        let (_lib, _) = tree.open_library(name).expect("loads");
        let r = tree.check_loaded(&[name]);
        if swap {
            assert!(
                matches!(&r, Err(FfiErr::ClosureOutside(w)) if w.contains("sealed memory file")),
                "{r:?}"
            );
        } else {
            assert!(r.is_ok(), "the tree's own link: {r:?}");
        }
    }
    std::fs::remove_dir_all(&work).ok();
}

/// The tree digest is the SHA-256 of the `library-files` text (`<path> <hex>` per file, build
/// order); control: changing one later file's bytes (a kernel object, not the shared object)
/// changes it.
#[test]
fn the_tree_digest_names_every_file() {
    use crate::{LoaderEnv, PinnedBytes, PinnedTree};
    use coral_tcb::digest::sha256;
    let hex = |d: &[u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let (so, co, co2) = (
        b"shared object".to_vec(),
        b"kernel object".to_vec(),
        b"kernel objecT".to_vec(),
    );
    let digest_of = |co: &[u8]| {
        let (ps, pc) = (sha256(&so), sha256(co));
        let (bs, bc) = (
            PinnedBytes::check(&so, &ps).expect("so"),
            PinnedBytes::check(co, &pc).expect("co"),
        );
        let tree = PinnedTree::build_with_env(
            &[("lib.so.1", &bs), ("library/k.co", &bc)],
            &LoaderEnv::default(),
        )
        .expect("builds");
        let text = format!("lib.so.1 {}\nlibrary/k.co {}\n", hex(&ps), hex(&pc));
        assert_eq!(
            tree.tree_digest(),
            sha256(text.as_bytes()),
            "the digest of the library-files text"
        );
        tree.tree_digest()
    };
    assert_ne!(
        digest_of(&co),
        digest_of(&co2),
        "a changed kernel object changes the tree digest"
    );
}

/// The directory check: a fresh tree passes; controls: an extra kernel object planted in the
/// directory, a link pointed at another file, and a missing file are each refused; a table (`.dat`)
/// whose bytes are not its pin never becomes pinned bytes, so no tree is built from it.
#[test]
fn the_tree_directory_holds_exactly_the_pinned_links() {
    use crate::{FfiErr, LoaderEnv, PinnedBytes, PinnedTree};
    use coral_tcb::digest::sha256;
    let (so, dat) = (b"shared object".to_vec(), b"solution table".to_vec());
    let (ps, pd) = (sha256(&so), sha256(&dat));
    let (bs, bd) = (
        PinnedBytes::check(&so, &ps).expect("so"),
        PinnedBytes::check(&dat, &pd).expect("dat"),
    );
    let files = [("lib.so.1", &bs), ("library/gfx90a/t.dat", &bd)];
    let refused = |r: Result<(), FfiErr>, what: &str| {
        assert!(
            matches!(&r, Err(FfiErr::ClosureOutside(w)) if w.contains("pinned tree directory")),
            "{what}: {r:?}"
        );
    };
    let tree = PinnedTree::build_with_env(&files, &LoaderEnv::default()).expect("builds");
    assert!(
        tree.check_dir().is_ok(),
        "the tree as built: {:?}",
        tree.check_dir()
    );
    // An extra code object beside the pinned table.
    let extra = tree.dir().expect("dir").join("library/gfx90a/planted.co");
    std::fs::write(&extra, b"planted").expect("plant");
    refused(tree.check_dir(), "a planted .co");
    std::fs::remove_file(&extra).expect("unplant");
    assert!(tree.check_dir().is_ok(), "back to the pinned links");
    // A pinned file's link pointed at a regular file with the same bytes.
    let link = tree.dir().expect("dir").join("library/gfx90a/t.dat");
    std::fs::remove_file(&link).expect("unlink");
    std::fs::write(&link, &dat).expect("a regular file");
    refused(tree.check_dir(), "a link replaced by a copy");
    // A missing file.
    std::fs::remove_file(&link).expect("remove");
    refused(tree.check_dir(), "a missing file");
    // A table byte changed: refused before any tree exists.
    let mut bad = dat.clone();
    bad[0] ^= 1;
    assert!(
        PinnedBytes::check(&bad, &pd).is_err(),
        "a .dat byte changed is not its pin"
    );
}

/// The symbol check: a symbol resolved on a tree library's handle lies in that object's loaded
/// segments and passes; planted control: an address from another loaded object (this test binary's
/// own function) is refused.
#[test]
fn a_symbol_outside_the_pinned_object_is_refused() {
    use crate::{FfiErr, LoaderEnv, PinnedBytes, PinnedTree};
    use coral_tcb::digest::sha256;
    let work = std::env::temp_dir().join(format!("coral-sym-test-{}", std::process::id()));
    std::fs::create_dir_all(&work).expect("work dir");
    let name = "libcoral_sym.so";
    let (bytes, _) = tiny_so(&work, name);
    let pin = sha256(&bytes);
    let b = PinnedBytes::check(&bytes, &pin).expect("pinned");
    let tree = PinnedTree::build_with_env(&[(name, &b)], &LoaderEnv::default()).expect("builds");
    let (lib, _) = tree.open_library(name).expect("loads");
    // SAFETY: the tiny library defines `int libcoral_sym_so_probe(void)`.
    let f: unsafe extern "C" fn() -> std::ffi::c_int =
        unsafe { lib.get("libcoral_sym_so_probe") }.expect("resolves");
    assert!(
        tree.check_symbol_in(name, f as usize).is_ok(),
        "the pinned object's own symbol"
    );
    let outside = a_symbol_outside_the_pinned_object_is_refused as fn() as usize;
    let r = tree.check_symbol_in(name, outside);
    assert!(
        matches!(&r, Err(FfiErr::ClosureOutside(w)) if w.contains("outside its loaded segments")),
        "{r:?}"
    );
    std::fs::remove_dir_all(&work).ok();
}

/// **A reused `/proc/self/fd/N` name is caught**: a library loaded from tree A's memory file passes
/// A's mapping check; the same loaded object judged as tree B's file (another memory file, as when
/// B's descriptor gets A's old number and the loader returns A's object for that name) is refused.
#[test]
fn a_reused_memory_file_name_is_refused() {
    use crate::{FfiErr, LoaderEnv, PinnedBytes, PinnedTree};
    use coral_tcb::digest::sha256;
    let work = std::env::temp_dir().join(format!("coral-reuse-test-{}", std::process::id()));
    std::fs::create_dir_all(&work).expect("work dir");
    let (a, _) = tiny_so(&work, "libcoral_reuse_a.so");
    let (b, _) = tiny_so(&work, "libcoral_reuse_b.so");
    let (pa, pb) = (sha256(&a), sha256(&b));
    let (ba, bb) = (
        PinnedBytes::check(&a, &pa).expect("a"),
        PinnedBytes::check(&b, &pb).expect("b"),
    );
    let ta = PinnedTree::build_with_env(&[("lib.so", &ba)], &LoaderEnv::default()).expect("tree a");
    let tb = PinnedTree::build_with_env(&[("lib.so", &bb)], &LoaderEnv::default()).expect("tree b");
    let (lib, d) = ta
        .open_library_fd("lib.so")
        .expect("a loads and maps its memory file");
    assert_eq!(d, pa);
    let name = ta.fd_path("lib.so").expect("in tree a");
    assert!(
        ta.check_fd_mapping("lib.so", &name).is_ok(),
        "a's object maps a's memory file"
    );
    let r = tb.check_fd_mapping("lib.so", &name);
    assert!(
        matches!(&r, Err(FfiErr::ClosureOutside(w)) if w.contains("does not map")),
        "{r:?}"
    );
    drop(lib);
    std::fs::remove_dir_all(&work).ok();
}

/// **The open itself asks that**: tree A is gone and its library still loaded, and a file of tree B
/// has the number that A's had. The loader gives A's object for that name, and the open refuses it.
/// It runs in a process of its own: a tree of another test that got the number meanwhile would be
/// refused too.
#[test]
fn an_open_under_a_reused_name_is_refused() {
    use crate::{FfiErr, LoaderEnv, PinnedBytes, PinnedTree};
    use coral_tcb::digest::sha256;
    const ALONE: &str = "CORAL_TEST_REUSED_NAME_ALONE";
    if std::env::var_os(ALONE).is_none() {
        let out = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args(["an_open_under_a_reused_name_is_refused", "--test-threads=1"])
            .env(ALONE, "1")
            .output()
            .expect("child runs");
        let said = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && said.contains("1 passed"), "{said}");
        return;
    }
    let work = std::env::temp_dir().join(format!("coral-reopen-test-{}", std::process::id()));
    std::fs::create_dir_all(&work).expect("work dir");
    let (a, _) = tiny_so(&work, "libcoral_reopen_a.so");
    let (b, _) = tiny_so(&work, "libcoral_reopen_b.so");
    let (pa, pb) = (sha256(&a), sha256(&b));
    let ba = PinnedBytes::check(&a, &pa).expect("a");
    let bb = PinnedBytes::check(&b, &pb).expect("b");
    let env = LoaderEnv::default();
    let ta = PinnedTree::build_with_env(&[("lib.so", &ba)], &env).expect("tree a");
    let (_a_stays, _) = ta.open_library_fd("lib.so").expect("a loads");
    let name = ta.fd_path("lib.so").expect("in tree a");
    drop(ta);
    let mut others = Vec::new();
    let tb = loop {
        let t = PinnedTree::build_with_env(&[("lib.so", &bb)], &env).expect("tree b");
        if t.fd_path("lib.so").as_ref() == Some(&name) {
            break t;
        }
        others.push(t);
        assert!(others.len() < 200, "{name} did not come free");
    };
    let r = tb.open_library_fd("lib.so").map(|(_, digest)| digest);
    assert!(
        matches!(&r, Err(FfiErr::ClosureOutside(w)) if w.contains("does not map")),
        "{r:?}"
    );
    std::fs::remove_dir_all(&work).ok();
}

/// The start-time environment image parses to its `NAME=value` pairs, so a loader variable set at
/// exec (and since removed from the current environment) is still refused.
#[test]
fn the_start_time_environment_is_read() {
    use crate::checks::env::EnvVar;
    use crate::checks::loaded::env_lines;
    use crate::LoaderEnv;
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;
    let pair = |v: EnvVar| (OsString::from_vec(v.name.0), OsString::from_vec(v.value.0));
    let refused = |raw: &[u8]| LoaderEnv::of(env_lines(raw).into_iter().map(pair)).refused();
    let raw = b"PATH=/bin\0LD_PRELOAD=/x.so\0EMPTY=\0NOEQ\0";
    let vars: Vec<_> = env_lines(raw).into_iter().map(pair).collect();
    let want = [
        ("PATH", "/bin"),
        ("LD_PRELOAD", "/x.so"),
        ("EMPTY", ""),
        ("NOEQ", ""),
    ];
    assert_eq!(vars, want.map(|(n, v)| (n.into(), v.into())));
    assert_eq!(refused(raw), Some("LD_PRELOAD"));
    assert_eq!(
        refused(b"PATH=/bin\0LD_AUDIT=\0"),
        None,
        "set empty: ignored"
    );
}

/// **The later-load check, pure** (`outside`): an object loaded since the snapshot passes only
/// as glibc's SSSD name-service module or as a `/proc/self/fd/N` object mapping a sealed pinned
/// file. Negative controls: the same `/proc/self/fd/N` name mapping another file or an unknown one,
/// a directory that only starts with `/proc/self/fd`, and any other path are refused; an object
/// already loaded at the snapshot is not judged again.
#[test]
fn a_later_load_passes_only_as_a_sealed_pinned_file() {
    use crate::outside;
    let before = vec![("/usr/lib/libold.so".to_string(), Some((2, 9)))];
    let sealed = [(1, 5)];
    let one = |p: &str, id: Option<(u64, u64)>| {
        vec![
            ("/usr/lib/libold.so".to_string(), Some((2, 9))),
            (p.to_string(), id),
        ]
    };
    assert_eq!(
        outside(&before, &[], &one("/proc/self/fd/5", Some((1, 5))), &sealed),
        None,
        "a sealed pinned file"
    );
    assert_eq!(
        outside(
            &before,
            &[],
            &one("/lib/x86_64-linux-gnu/libnss_sss.so.2", None),
            &sealed
        ),
        None,
        "sss"
    );
    assert_eq!(
        outside(&before, &[], &one("", None), &sealed),
        None,
        "the executable's empty name"
    );
    for (p, id) in [
        ("/proc/self/fd/5", Some((1, 6))),
        ("/proc/self/fd/5", None),
        ("/proc/self/fdx/5", Some((1, 5))),
        ("/tmp/libx.so", Some((1, 5))),
    ] {
        assert_eq!(
            outside(&before, &[], &one(p, id), &sealed).as_deref(),
            Some(p),
            "{p} mapping {id:?} is refused"
        );
    }
    assert_eq!(
        outside(&before, &[], &one("/proc/self/fd/5", Some((1, 5))), &[]).as_deref(),
        Some("/proc/self/fd/5")
    );
}

/// **A memory file that is no sealed pinned file is refused by the later-load check, on real
/// loads**: a tiny library loaded from a tree's sealed memory file (`/proc/self/fd/N`) passes
/// `outside` against the process's sealed-file registry; the same bytes written to an unsealed
/// memory file of this test's own and loaded from its `/proc/self/fd/M` are refused, though the
/// name has the same form.
#[test]
fn an_unsealed_memory_file_load_is_refused() {
    use crate::{loaded_ids, outside, sealed_ids, LoadedLibrary, LoaderEnv, PinnedBytes, PinnedTree};
    use coral_tcb::digest::sha256;
    use std::io::Write;
    use std::os::fd::FromRawFd;
    unsafe extern "C" {
        fn memfd_create(name: *const std::ffi::c_char, flags: std::ffi::c_uint) -> std::ffi::c_int;
    }
    let work = std::env::temp_dir().join(format!("coral-unsealed-test-{}", std::process::id()));
    std::fs::create_dir_all(&work).expect("work dir");
    let (so, _) = tiny_so(&work, "libcoral_unsealed.so");
    let pin = sha256(&so);
    let b = PinnedBytes::check(&so, &pin).expect("pinned");
    let tree = PinnedTree::build_with_env(&[("lib.so", &b)], &LoaderEnv::default()).expect("tree");
    let (lib, _) = tree
        .open_library_fd("lib.so")
        .expect("loads from its sealed memory file");
    let judged = |name: &str| {
        let now: Vec<_> = loaded_ids()
            .into_iter()
            .filter(|(p, _)| p == name)
            .collect();
        assert_eq!(now.len(), 1, "{name} is loaded once");
        outside(&[], &[], &now, &sealed_ids().expect("registry"))
    };
    let pinned = tree.fd_path("lib.so").expect("in the tree");
    assert_eq!(judged(&pinned), None, "a sealed pinned file passes");
    // Take a descriptor number that no loaded object is named after, since the loader would return
    // that object for the name. A number that another test's library is still loaded under is kept
    // open and skipped.
    let mut held = Vec::new();
    let (mut file, name) = loop {
        // SAFETY: a NUL-terminated name and flag 0.
        let fd = unsafe { memfd_create(c"coral-unsealed".as_ptr(), 0) };
        assert!(fd >= 0, "memfd_create");
        // SAFETY: `fd` is a descriptor memfd_create just returned, owned by nothing else.
        let file = unsafe { std::fs::File::from_raw_fd(fd) };
        let name = format!("/proc/self/fd/{fd}");
        if !loaded_ids().iter().any(|(p, _)| *p == name) {
            break (file, name);
        }
        held.push(file);
    };
    file.write_all(&so).expect("write");
    let other = LoadedLibrary::open(&name).expect("the loader maps the unsealed memory file");
    assert_eq!(
        judged(&name).as_deref(),
        Some(name.as_str()),
        "an unsealed memory file is refused"
    );
    drop(other);
    drop(lib);
    drop((file, held));
    std::fs::remove_dir_all(&work).ok();
}

/// **The system preload list fails closed** (`preload_list`): a missing file or one of only ASCII
/// whitespace names nothing; any other content is returned as its raw bytes (a non-UTF-8 path
/// included, never lossily decoded or dropped); a file that cannot be read (here a directory)
/// refuses as `unreadable`.
#[test]
fn the_preload_list_fails_closed() {
    use crate::preload_list;
    use std::os::unix::ffi::OsStrExt;
    let work = std::env::temp_dir().join(format!("coral-preload-test-{}", std::process::id()));
    std::fs::create_dir_all(&work).expect("work dir");
    assert_eq!(
        preload_list(&work.join("missing")),
        None,
        "a missing list names nothing"
    );
    let blank = work.join("blank");
    std::fs::write(&blank, b" \n\t\n").expect("write");
    assert_eq!(preload_list(&blank), None, "whitespace names nothing");
    let raw = [0xff, b'/', b'x', b'\n'];
    let bad = work.join("non-utf8");
    std::fs::write(&bad, raw).expect("write");
    assert_eq!(
        preload_list(&bad).as_deref().map(|v| v.as_bytes()),
        Some(&raw[..]),
        "non-UTF-8 bytes refuse"
    );
    let named = work.join("named");
    std::fs::write(&named, b"/usr/lib/libhook.so\n").expect("write");
    assert_eq!(
        preload_list(&named).as_deref().map(|v| v.as_bytes()),
        Some(&b"/usr/lib/libhook.so\n"[..])
    );
    let dir = work.join("a-directory");
    std::fs::create_dir_all(&dir).expect("dir");
    assert_eq!(
        preload_list(&dir),
        Some("unreadable".into()),
        "an unreadable list refuses"
    );
    std::fs::remove_dir_all(&work).ok();
}

/// **`id_in_maps` gives a file the id of a library loaded from it**, whatever `stat` says: on an
/// overlay `stat` may name another device (Linux 6.1), and only there does this test tell the two
/// apart. Two files have two ids, and an empty file has none.
#[test]
fn a_file_has_the_id_that_a_library_loaded_from_it_has() {
    let libc = crate::loaded_ids()
        .into_iter()
        .find(|(p, _)| p.contains("/libc.so"))
        .expect("the C library is loaded");
    let of = |p: &std::path::Path| crate::id_in_maps(&std::fs::File::open(p).expect("it opens"));
    let id = of(std::path::Path::new(&libc.0)).expect("it maps");
    assert_eq!(Some(id), libc.1, "{}", libc.0);

    let dir = crate::private_dir().expect("a folder");
    let (one, two, none) = (dir.join("one"), dir.join("two"), dir.join("none"));
    for (p, bytes) in [(&one, &b"1"[..]), (&two, b"1"), (&none, b"")] {
        std::fs::write(p, bytes).expect("written");
    }
    assert_eq!(of(&one).expect("it maps"), of(&one).expect("it maps"));
    assert_ne!(of(&one).expect("it maps"), of(&two).expect("it maps"));
    assert!(of(&none).is_err());
    std::fs::remove_dir_all(&dir).expect("the folder goes");
}

/// **The kernel's own list of this process is read whole**: every line of it is in the form that
/// the check knows, the stack and the code of the kernel in it too, and so is a line whose path has
/// a blank or whose file is deleted. The code of a test and a file that is mapped are found in it.
/// A list with a line in another form, or cut within one, is refused whole; the address at the end
/// of a mapping is not in it.
#[test]
fn the_real_list_of_mappings_is_read() {
    use crate::checks::loaded::{mapped_id, mappings, Mapping};
    use std::os::unix::fs::MetadataExt;
    let raw = std::fs::read("/proc/self/maps").expect("the list");
    let all = mappings(&raw).expect("each line in the form known");
    let lines = raw.split(|b| *b == b'\n').filter(|l| !l.is_empty()).count();
    assert_eq!(all.len(), lines, "one for each line");
    let has = |w: &[u8]| raw.windows(w.len()).any(|x| x == w);
    assert!(
        has(b"[stack]") && has(b"[vdso]"),
        "the kernel's own are in it"
    );
    let code = the_real_list_of_mappings_is_read as fn() as usize;
    let exe = std::fs::File::open("/proc/self/exe").expect("the program");
    assert_eq!(
        crate::pinned_tree::mapped_file_id(code).expect("mapped"),
        crate::id_in_maps(&exe).expect("mapped")
    );

    let name = std::env::temp_dir().join(format!("coral a blank {}", std::process::id()));
    std::fs::write(&name, b"some bytes").expect("written");
    let file = std::fs::File::open(&name).expect("open");
    let blank = crate::id_in_maps(&file).expect("a path with a blank");
    std::fs::remove_file(&name).expect("removed");
    let deleted = crate::id_in_maps(&file).expect("a deleted file");
    assert_eq!(blank, deleted);
    assert_eq!(blank.1, file.metadata().expect("its numbers").ino());

    let line =
        b"7f00-7f10 r-xp 00000000 fe:01 42                         /usr/lib/a b.so (deleted)\n";
    let one = Mapping {
        start: 0x7f00,
        end: 0x7f10,
        file: (0xfe01, 42),
    };
    assert_eq!(mappings(line), Some(vec![one]));
    assert_eq!(mapped_id(line, 0x7f0f), Some((0xfe01, 42)));
    assert_eq!(mapped_id(line, 0x7eff), None);
    assert_eq!(mapped_id(line, 0x7f10), None, "the end is not in it");
    for bad in [
        &b"7f00-7f10 r-xp 00000000 fe:01"[..],
        b"7f00 r-xp 00000000 fe:01 42\n",
        b"7f00-7f10 r-xp 00000000 fe01 42\n",
        b"7f00-7f10 r-xp 00000000 fe:01 4x\n",
        b"7F00-7f10 r-xp 00000000 fe:01 42\n",
        b"7f00-10000000000000000 r-xp 00000000 fe:01 42\n",
        b"7f00-7f10 r-xp 00000000 fe:01 18446744073709551616\n",
    ] {
        assert_eq!(mappings(bad), None, "{}", String::from_utf8_lossy(bad));
        assert_eq!(mapped_id(&[line, bad].concat(), 0x7f00), None);
    }
    let most = b"0-ffffffffffffffff r-xp 0 0:0 18446744073709551615\n";
    assert_eq!(mapped_id(most, 0), Some((0, u64::MAX)));
    // The device as `st_dev` has it, past its first twelve and eight bits.
    let wide = b"0-1 r-xp 0 12345:abcde 7\n";
    assert_eq!(mapped_id(wide, 0), Some((0x0001_2000_abc3_45de, 7)));
}

/// A file that is not the checked bytes is refused by its reason: one byte off at the first, a
/// middle or the last place, one byte fewer, one more. The bytes themselves pass.
#[test]
fn a_sealed_copy_that_differs_in_one_byte_is_refused() {
    use crate::pinned_tree::holds_exactly;
    use std::io::Write;
    let bytes: Vec<u8> = (0..=250).cycle().take(3 * 4096 + 7).collect();
    let path = std::env::temp_dir().join(format!("coral-sealed-copy-{}", std::process::id()));
    let said = |copy: &[u8]| {
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .expect("opens");
        file.write_all(copy).expect("writes");
        holds_exactly(&file, &bytes).map_err(|e| e.to_string())
    };
    assert_eq!(said(&bytes), Ok(()));
    for at in [0, bytes.len() / 2, bytes.len() - 1] {
        let mut copy = bytes.clone();
        copy[at] ^= 1;
        let why = said(&copy).expect_err("one byte differs");
        assert!(why.contains("differ from the checked ones"), "{at}: {why}");
    }
    for copy in [&bytes[1..], &[&bytes[..], &[0]].concat()[..]] {
        let why = said(copy).expect_err("another length");
        assert!(why.contains("size is not the byte count"), "{why}");
    }
    std::fs::remove_file(&path).expect("removes");
}
