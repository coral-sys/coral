//! The checks of the CUDA opening that can be tested without an opening (assumption
//! std/drivers/cuda, cuda-closure). The opening itself is tested in tests/opening.rs.
use std::path::{Path, PathBuf};
use std::process::Command;

use coral_driver_ffi::outside;
use coral_ffi_fakes::stub_library::{starts_a_child, stub_bytes};

use crate::closure::{name_refused, with_own, ALLOWED, REFUSED_PREFIXES};
use crate::driver::{find, version_in, DriverBuild, Seen};

/// A new folder of the test's own.
fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("coral-cuda-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a folder");
    dir
}

/// The file at `path`, read as the opening reads it.
fn seen(path: &Path) -> Seen {
    Seen::read(path.to_str().expect("a path"))
        .expect("it reads")
        .0
}

/// Whether this process runs the test `name` alone. If it does not, the test runs in a process of
/// its own, and passes there.
fn alone(name: &str) -> bool {
    const ALONE: &str = "CORAL_TEST_CUDA_ALONE";
    if std::env::var_os(ALONE).is_some() {
        return true;
    }
    let _child = starts_a_child();
    let out = Command::new(std::env::current_exe().expect("this test binary"))
        .args([name, "--test-threads=1"])
        .env(ALONE, "1")
        .output()
        .expect("it runs");
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success() && said.contains("1 passed"), "{said}");
    false
}

/// Builds the library `out`, which creates the file `mark` when it is loaded, even if the load then
/// fails.
fn leaves_a_mark(out: &Path, mark: &Path) {
    let source = out.with_extension("c");
    let code =
        "#include <stdio.h>\n__attribute__((constructor)) static void ran(void) { fclose(fopen(MARK, \"w\")); }\n";
    std::fs::write(&source, code).expect("written");
    let _child = starts_a_child();
    let made = Command::new("cc")
        .args([
            "-shared",
            "-fPIC",
            &format!("-DMARK=\"{}\"", mark.display()),
            "-o",
        ])
        .args([out, &source])
        .output()
        .expect("cc");
    assert!(
        made.status.success(),
        "{}",
        String::from_utf8_lossy(&made.stderr)
    );
}

/// **A file that was overwritten after it was read is refused before it is loaded.** Control:
/// renaming the file after it was loaded changes nothing.
#[test]
fn a_file_changed_after_it_was_read_is_refused() {
    let dir = folder("changed");
    let code = stub_bytes(&["one"]).expect("a library");
    let read = |name: &str| {
        let path = dir.join(name);
        std::fs::write(&path, &code).expect("written");
        (seen(&path), path)
    };
    let (good, path) = read("libgood.so");
    good.load().expect("it loads");
    std::fs::rename(&path, dir.join("away")).expect("moved away after the load");
    // One byte longer: the change time alone may not differ when both writes fall in one tick of
    // the clock.
    let (file, path) = read("libwritten.so");
    std::fs::write(&path, [&code[..], &[0]].concat()).expect("written over");
    let why = file.load().err().expect("refused").to_string();
    assert!(
        why.contains("was replaced or changed after its SHA-256 was taken: (device, inode) "),
        "{why}"
    );
    assert!(why.contains("[] is mapped"), "before the load: {why}");
    std::fs::remove_dir_all(&dir).expect("the folder goes");
}

/// **What is loaded is the file that was read, whatever the path names by then.** The driver's
/// names are links. A link that is pointed at another file leaves the first file unchanged, so
/// checking the open file cannot reveal it. The other library here would leave a mark. Control:
/// loaded itself, it does.
#[test]
fn a_link_that_is_turned_loads_what_was_read() {
    let dir = folder("turned");
    let (one, other, mark, path) = (
        dir.join("libone.so"),
        dir.join("other.so"),
        dir.join("ran"),
        dir.join("liblink.so"),
    );
    std::fs::write(&one, stub_bytes(&["one"]).expect("a library")).expect("written");
    leaves_a_mark(&other, &mark);
    std::os::unix::fs::symlink(&one, &path).expect("a link");
    let first = seen(&path);
    std::fs::remove_file(&path).expect("it goes");
    std::os::unix::fs::symlink(&other, &path).expect("a link");
    first.load().expect("the file that was read");
    assert!(!mark.exists(), "the other file's code ran");
    seen(&path).load().expect("it loads");
    assert!(mark.exists(), "control: the other file leaves its mark");
    std::fs::remove_dir_all(&dir).expect("the folder goes");
}

/// **A file put in the place of the one that was read runs no code.** The one that was read is
/// either loaded, or refused when its change time shows that it lost its name.
#[test]
fn a_file_put_in_its_place_runs_no_code() {
    let dir = folder("ran");
    let (other, mark, path) = (dir.join("other.so"), dir.join("ran"), dir.join("libone.so"));
    leaves_a_mark(&other, &mark);
    std::fs::write(&path, stub_bytes(&["one"]).expect("a library")).expect("written");
    let file = seen(&path);
    std::fs::rename(&other, &path).expect("replaced");
    if let Err(why) = file.load() {
        assert!(
            why.to_string().contains("[] is mapped"),
            "before the load: {why}"
        );
    }
    assert!(!mark.exists(), "its code ran");
    seen(&path).load().expect("it loads");
    assert!(mark.exists(), "control: the other file leaves its mark");
    std::fs::remove_dir_all(&dir).expect("the folder goes");
}

/// **The load itself asks that**: a library stays loaded after its file was closed, and another
/// file gets its descriptor's number. The loader hands out the old library for the name, and the
/// load is refused. It runs in a process of its own: the file of another test that got the number
/// meanwhile would be refused too.
#[test]
fn a_load_under_a_reused_name_is_refused() {
    if !alone("a_load_under_a_reused_name_is_refused") {
        return;
    }
    let dir = folder("reused");
    let code = stub_bytes(&["one"]).expect("a library");
    let [a, b] = ["liba.so", "libb.so"].map(|name| {
        std::fs::write(dir.join(name), &code).expect("written");
        dir.join(name)
    });
    let first = seen(&a);
    let name = first.name();
    let _stays = first.load().expect("it loads");
    drop(first);
    let mut others = Vec::new();
    let second = loop {
        let file = seen(&b);
        if file.name() == name {
            break file;
        }
        others.push(file);
        assert!(others.len() < 200, "{name} did not come free");
    };
    let why = second.load().err().expect("refused").to_string();
    assert!(
        why.contains("was replaced or changed after its SHA-256 was taken")
            && !why.contains("[] is mapped"),
        "after the load: {why}"
    );
    std::fs::remove_dir_all(&dir).expect("the folder goes");
}

/// **An object under the file's name that maps another file is refused.** The loader identifies a
/// library by its name, so when a descriptor's number is reused it hands out the library that was
/// loaded under that name before. Control: under its own name the file passes.
#[test]
fn another_file_under_its_name_is_refused() {
    let dir = folder("name");
    let code = stub_bytes(&["one"]).expect("a library");
    let [a, b] = ["liba.so", "libb.so"].map(|name| {
        std::fs::write(dir.join(name), &code).expect("written");
        seen(&dir.join(name))
    });
    let _loaded = [a.load().expect("it loads"), b.load().expect("it loads")];
    assert!(a.check_loaded(&a.name()).is_ok() && b.check_loaded(&b.name()).is_ok());
    let why = b
        .check_loaded(&a.name())
        .expect_err("a's object is not b's")
        .to_string();
    assert!(
        why.contains("is mapped") && !why.contains("[] is mapped"),
        "{why}"
    );
    std::fs::remove_dir_all(&dir).expect("the folder goes");
}

/// Builds the library `name` in `dir`, which needs `needs`, and gives its bytes' SHA-256.
fn needing(dir: &Path, name: &str, needs: &[&Path]) -> [u8; 32] {
    let out = dir.join(name);
    let _child = starts_a_child();
    let made = Command::new("cc")
        .args(["-shared", "-Wl,--no-as-needed"])
        .args([&format!("-Wl,-soname,{name}"), "-o"])
        .arg(&out)
        .args(needs)
        .output()
        .expect("cc");
    assert!(
        made.status.success(),
        "{}",
        String::from_utf8_lossy(&made.stderr)
    );
    coral_tcb::digest::sha256(&std::fs::read(out).expect("its bytes"))
}

/// **The driver loads what it needs first**: the system's libraries, then each file behind those
/// that it needs. This `libcuda` needs a file that the list names after it, and a library of the
/// system that this process has not loaded; one that comes in with the driver's own files is
/// refused. It runs in a process of its own, for a library that another test loads meanwhile would
/// be refused too.
#[test]
fn the_driver_loads_what_it_needs_first() {
    if !alone("the_driver_loads_what_it_needs_first") {
        return;
    }
    let root = folder("order");
    let (there, else_where) = (root.join("usr/lib64"), root.join("elsewhere"));
    let says = root.join("proc/driver/nvidia");
    for d in [&there, &else_where, &says] {
        std::fs::create_dir_all(d).expect("a folder");
    }
    std::fs::write(
        says.join("version"),
        "NVRM version: NVIDIA UNIX  1.2.3  Thu\n",
    )
    .expect("written");
    // Only its name is used: the loader finds the system's.
    needing(&else_where, "librt.so.1", &[]);
    let other = needing(&there, "libcoral_other.so.1", &[]);
    let needs = [
        there.join("libcoral_other.so.1"),
        else_where.join("librt.so.1"),
    ];
    let sha256 = needing(&there, "libcuda.so.1", &[&needs[0], &needs[1]]);
    let build = DriverBuild {
        version: "1.2.3",
        sha256,
        others: Box::leak(Box::new([("libcoral_other.so.1", other)])),
        for_nccl: &[],
    };
    let maps = || std::fs::read_to_string("/proc/self/maps").expect("the process's maps");
    assert!(!maps().contains("librt"), "it is loaded before the driver");
    let found = find(&[build], root.to_str().expect("a path")).expect("it is on the list");
    let _driver = found.load().expect("it loads");
    assert!(maps().contains("librt"));
    std::fs::remove_dir_all(&root).expect("the folder goes");
}

#[test]
fn the_version_is_read_from_the_kernel_modules_line() {
    let open = "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  580.196.07  Release Build  (b@1.2)  Tue\nGCC version: 9.4.0\n";
    assert_eq!(version_in(open), Some("580.196.07"));
    assert_eq!(
        version_in("NVRM version: NVIDIA UNIX x86_64 Kernel Module  590.48  Thu\n"),
        Some("590.48")
    );
    for none in [
        "",
        "GCC version: 9.4.0\n",
        "NVRM version: NVIDIA UNIX for x86_64\n",
        "NVRM version: a.1 1..2 .3 7\n",
    ] {
        assert_eq!(version_in(none), None, "{none:?}");
    }
}

/// **Each prefix refuses its names, and each allowed name has one of the prefixes and a reason.** A
/// name that only contains a prefix further on passes.
#[test]
fn the_names_are_refused_by_their_prefix() {
    for p in REFUSED_PREFIXES {
        assert!(name_refused(p) && name_refused(&format!("{p}X")), "{p}");
        assert!(!name_refused(&format!("MY_{p}")), "MY_{p}");
    }
    for (name, why) in ALLOWED {
        assert!(
            !name_refused(name) && name_refused(&format!("{name}_X")) && !why.is_empty(),
            "{name}"
        );
    }
}

/// **Only the files that were asked for are added to the objects of the open.** A library from
/// outside that is loaded at the same moment is left out, so the next check refuses it, also when
/// it has the name of one of those files or when the file it maps is unknown.
#[test]
fn a_stranger_beside_the_files_for_nccl_is_left_out() {
    let object = |path: &str, file: Option<(u64, u64)>| (path.to_string(), file);
    let was = [object("/lib/libc.so.6", Some((1, 1)))];
    let (own, id) = (object("/proc/self/fd/9", Some((1, 9))), (1, 9));
    for stranger in [
        object("/tmp/liboutside.so", Some((1, 7))),
        object("/proc/self/fd/9", Some((1, 7))),
        object("/tmp/liboutside.so", None),
    ] {
        let now = [was[0].clone(), stranger.clone(), own.clone()];
        let there = with_own(&was, &now, &[id]);
        assert_eq!(
            there
                .iter()
                .filter(|o| !was.contains(o))
                .collect::<Vec<_>>(),
            [&own],
            "{stranger:?}"
        );
        assert_eq!(outside(&there, &[], &now, &[]), Some(stranger.0));
        assert_eq!(
            outside(&there, &[], &[was[0].clone(), own.clone()], &[]),
            None
        );
    }
}
